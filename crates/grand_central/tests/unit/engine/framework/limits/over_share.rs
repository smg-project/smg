//! A request above the host's share but within the stated per-minute amount can pass only on
//! a full counter. It leaves debt if charged. Above the stated amount no retry helps.

use super::{at_default::hint, *};

/// `tokens` is the full rate per minute, before applying `share`.
fn shared(tokens: u32, share: f64) -> Limit {
    Limit::new(RateLimitBy::Admission, None, Some(tokens), share).enforcing(true)
}

/// At 125 tokens per second, the next 500 must wait for both the 500 owed and its own 500.
#[test]
fn a_request_over_its_hosts_share_passes_a_full_counter_and_leaves_a_debt() {
    let limit = shared(60_000, 0.125);
    assert_eq!(hint(&limit, 8_000, MINUTE), None, "a full counter");
    assert_eq!(limit.spent(NOBODY), Some(8_000.0), "taken whole");
    assert_eq!(hint(&limit, 500, MINUTE), Some(8));
    assert_eq!(hint(&limit, 8_000, MINUTE), Some(64));
    assert_eq!(hint(&limit, 500, MINUTE + 9 * SECOND), None);

    let other = shared(60_000, 0.125);
    assert_eq!(hint(&other, 1, MINUTE), None);
    assert_eq!(hint(&other, 8_000, MINUTE), Some(1), "one token spent");
}

#[test]
fn the_stated_amount_bounds_what_a_full_counter_passes() {
    for (tokens, passed) in [
        (7_500, true),
        (7_501, true),
        (60_000, true),
        (60_001, false),
    ] {
        let limit = shared(60_000, 0.125);
        assert_eq!(
            hint(&limit, tokens, MINUTE),
            (!passed).then_some(0),
            "{tokens}"
        );
        let taken = if passed { f64::from(tokens) } else { 0.0 };
        assert_eq!(limit.spent(NOBODY), Some(taken), "{tokens}");
    }
    let whole = shared(60_000, 1.0);
    assert_eq!(
        hint(&whole, 60_001, MINUTE),
        Some(0),
        "over the whole amount"
    );
    assert_eq!(hint(&whole, 60_000, MINUTE), None);
}

/// The quarter share refills 15,000 tokens per minute. Its ten-second bucket holds 2,500.
#[test]
fn a_share_under_a_short_bucket_is_bounded_by_the_stated_amount_too() {
    let part = Limit::new(RateLimitBy::Admission, None, Some(60_000), 0.25);
    let part = part.bursting(10).enforcing(true);
    assert_eq!(hint(&part, 20_000, MINUTE), None);
    assert_eq!(part.spent(NOBODY), Some(20_000.0), "taken whole");
    // 17,501 are owed for one token more: seventy seconds and a part.
    assert_eq!(hint(&part, 1, MINUTE), Some(71));

    let whole = Limit::new(RateLimitBy::Admission, None, Some(60_000), 1.0);
    let whole = whole.bursting(10).enforcing(true);
    assert_eq!(hint(&whole, 30_000, MINUTE), None);
    assert_eq!(hint(&whole, 60_001, MINUTE), Some(0));
}

#[test]
fn a_limit_that_counts_alone_judges_a_request_over_its_share_the_same() {
    let limit = Limit::new(RateLimitBy::Admission, None, Some(60_000), 0.125);
    assert_eq!(limit.charge(NOBODY, 8_000, MINUTE, |_| ()), Answer::Passed);
    assert_eq!(limit.spent(NOBODY), Some(8_000.0));
    assert_eq!(
        limit.charge(NOBODY, 500, MINUTE, |_| ()),
        Answer::WouldRefuse
    );
    let full = 3 * MINUTE;
    assert_eq!(
        limit.charge(NOBODY, 60_001, full, |_| ()),
        Answer::WouldRefuse
    );
}

/// The four simultaneous full amounts take four minutes to refill, preserving the aggregate rate.
#[test]
fn four_hosts_of_a_quarter_each_pass_one_request_of_the_whole_amount() {
    for _ in 0..4 {
        let host = shared(60_000, 0.25);
        assert_eq!(hint(&host, 60_000, MINUTE), None);
        assert_eq!(hint(&host, 1_000, MINUTE), Some(184));
        assert_eq!(hint(&host, 60_000, MINUTE), Some(240));
        assert_eq!(hint(&host, 60_000, 5 * MINUTE), None, "four minutes on");
    }
}

/// The worst minute includes both endpoints. Each host spends its default one-minute bucket,
/// then the stated amount at refill. A ten-second bucket can fit nearly that much in 59 seconds.
#[test]
fn one_minute_hands_out_one_amount_more_than_the_hosts() {
    let passed = |host: &Limit, tokens: u32, now: u64| match hint(host, tokens, now) {
        None => tokens,
        Some(_) => 0,
    };
    let (mut whole_minute, mut inside) = (0, 0);
    for _ in 0..4 {
        let host = shared(60_000, 0.25);
        whole_minute += passed(&host, 15_000, MINUTE);
        let early = 2 * MINUTE - SECOND - SECOND / 2;
        assert_eq!(hint(&host, 60_000, early), Some(2), "not full yet");
        whole_minute += passed(&host, 60_000, 2 * MINUTE);

        let host = Limit::new(RateLimitBy::Admission, None, Some(60_000), 0.25);
        let host = host.bursting(10).enforcing(true);
        inside += passed(&host, 2_500, MINUTE);
        for second in 1..=49 {
            inside += passed(&host, 250, MINUTE + second * SECOND);
        }
        let early = MINUTE + 57 * SECOND + SECOND / 2;
        assert_eq!(hint(&host, 60_000, early), Some(2), "not full yet");
        inside += passed(&host, 60_000, MINUTE + 59 * SECOND);
    }
    assert_eq!(whole_minute, 5 * 60_000, "five amounts over four hosts");
    assert_eq!(inside, 5 * 60_000 - 1_000, "inside fifty-nine seconds");
}

#[test]
fn a_limit_of_two_amounts_charges_a_request_over_its_share_whole_or_not() {
    let both = |requests| {
        let limit = Limit::new(RateLimitBy::Admission, Some(requests), Some(60_000), 0.125);
        limit.enforcing(true)
    };
    let spent = |limit: &Limit| {
        let requests = limit.spent_of(NOBODY, LimitAmount::Requests);
        (requests, limit.spent(NOBODY))
    };
    let limit = both(80);
    assert_eq!(hint(&limit, 8_000, MINUTE), None, "the tokens stand full");
    assert_eq!(spent(&limit), (Some(1.0), Some(8_000.0)), "both taken");

    let limit = both(80);
    assert_eq!(hint(&limit, 1, MINUTE), None);
    assert_eq!(hint(&limit, 8_000, MINUTE), Some(1), "one token spent");
    assert_eq!(spent(&limit), (Some(1.0), Some(1.0)), "neither taken");

    // At one request per minute the tokens have refilled before the request has.
    let limit = both(8);
    assert_eq!(hint(&limit, 1, MINUTE), None);
    let later = MINUTE + 30 * SECOND + SECOND / 2;
    assert_eq!(hint(&limit, 8_000, later), Some(30), "the requests lack");
    assert_eq!(limit.spent(NOBODY), Some(0.0), "no token taken");
}

#[test]
fn a_request_over_its_share_that_a_second_limit_refuses_charges_neither() {
    let refused = |limits: &[Limit], tokens, now| {
        let refused = judge(limits, true, NOBODY, tokens, now, |_| ());
        refused.map(|no_room| no_room.retry_after_secs)
    };
    let spent = |limits: &[Limit]| (limits[0].spent(NOBODY), limits[1].spent(NOBODY));

    let limits = [shared(60_000, 0.125), shared(4_000, 1.0)];
    assert_eq!(refused(&limits, 8_000, MINUTE), Some(0), "over the second");
    assert_eq!(spent(&limits), (Some(0.0), Some(0.0)));

    let limits = [shared(60_000, 0.125), shared(120_000, 1.0)];
    assert_eq!(refused(&limits, 1, MINUTE), None);
    assert_eq!(
        refused(&limits, 8_000, MINUTE),
        Some(1),
        "the first is not full"
    );
    assert_eq!(spent(&limits), (Some(1.0), Some(1.0)));
    assert_eq!(refused(&limits, 8_000, MINUTE + SECOND), None);
    assert_eq!(spent(&limits), (Some(8_000.0), Some(8_000.0)));
}
