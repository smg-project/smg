use super::*;

/// What a request that asks `asked` lacks of a budget of `budget` a minute
/// of which `spent` is spent.
fn lack(asked: f64, spent: f64, budget: f64) -> Lack {
    Lack {
        asked,
        spent,
        budget,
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
