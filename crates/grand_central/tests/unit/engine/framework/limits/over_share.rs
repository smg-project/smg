//! The cases of a host that holds a share of a limit. A request that asks
//! more than the host's part of an amount, and no more than the amount as
//! the limit states it, passes a full counter and leaves a debt. One that
//! asks more than the stated amount is refused with no retry, as before.

use super::{at_default::hint, *};

/// A limit by admission in `enforce` of `tokens` tokens a minute, in a
/// host that holds `share` of it.
fn shared(tokens: u32, share: f64) -> Limit {
    Limit::new(RateLimitBy::Admission, None, Some(tokens), share).enforcing(true)
}

/// Eight hosts share sixty thousand tokens a minute: 7,500 each. A request
/// of 8,000 asks more than its host's part, and was refused each time with
/// the hint that no retry helps. It passes a full counter, taken whole,
/// and the counter owes five hundred over its bucket. A request of five
/// hundred then waits eight seconds, and a second one of 8,000 waits for
/// the counter full, sixty-four. With one token spent, the request waits
/// for the counter full as well.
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

/// The edges at that share. The host's part fits as before. One token
/// more, and the whole stated amount, pass a full counter. One token over
/// the stated amount is refused with the hint that no retry helps, and
/// takes nothing. At the whole share the stated amount is the host's own
/// budget, so nothing turns there.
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

/// A share and a short bucket together: a quarter of sixty thousand under
/// ten seconds of burst is a budget of 15,000 and a bucket of 2,500. A
/// request of 20,000 asks more than both and no more than the stated
/// amount: it passes a full counter. At the whole share, ten seconds of
/// burst hold 10,000, and a request of 30,000 passes a full counter as
/// before, while one over the stated amount is still refused for good.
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

/// A limit that counts alone judges by the same rule: the request over its
/// host's share counts as passed and is charged, the one behind its debt
/// counts as one the limit would refuse, and so does a request over the
/// stated amount at a full counter.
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

/// Four hosts hold a quarter of the limit each. Each passes one request of
/// the whole stated amount from its full counter: four amounts at once.
/// Each then keeps a request of a thousand out for 184 seconds, and a
/// second request of the whole amount for four minutes, so the rate over
/// those minutes stays the limit's.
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

/// What one minute hands out at its worst where four hosts hold a quarter
/// of sixty thousand tokens each: five amounts, one more than the hosts.
/// Each host hands out its own part in small requests and then one request
/// of the whole amount. With no seconds of burst stated, a request takes
/// the bucket of 15,000 at an instant, the counter stands full again a
/// minute on, and a request of 60,000 passes it: 75,000 a host between the
/// two ends of one minute. Under ten seconds of burst the same order runs
/// inside the minute: the bucket of 2,500, then the refill as it comes for
/// forty-nine seconds, then nothing for ten, and the large request at the
/// fifty-ninth: 74,750 a host. The rate does not move: each host then
/// keeps its key out for four minutes, as the case above reads.
#[test]
fn one_minute_hands_out_one_amount_more_than_the_hosts() {
    // What the host passes of one request: its tokens, or nothing.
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

/// A limit that states requests and tokens, in a host that holds an eighth
/// of it: ten requests and 7,500 tokens. A request of 8,000 tokens fits the
/// requests' amount and asks more than the tokens' budget, so it needs the
/// tokens' counter full. Where one amount has no room, neither is charged:
/// with one token spent the request takes no request either, and with the
/// requests spent it takes no token from a full counter.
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

    // One request a minute for this host. Half a minute behind the first,
    // the tokens stand full again and half a request does not.
    let limit = both(8);
    assert_eq!(hint(&limit, 1, MINUTE), None);
    let later = MINUTE + 30 * SECOND + SECOND / 2;
    assert_eq!(hint(&limit, 8_000, later), Some(30), "the requests lack");
    assert_eq!(limit.spent(NOBODY), Some(0.0), "no token taken");
}

/// Two limits of one admission that both enforce. A request that one of
/// them refuses charges neither. The second refuses for good a request
/// that the first would pass from its full counter. With one token spent
/// the first refuses a request that the second has room for. A second
/// later both pass it, and both are charged it whole.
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
