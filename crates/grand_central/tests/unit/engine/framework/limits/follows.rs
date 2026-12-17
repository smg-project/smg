//! With `share: auto`, the divisor is the number of hosts that decide independently.
//! A turn settles at the old rate before applying the new share to the remaining spend.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use super::{at_default::hint, *};

/// Tokens per minute with `seconds` of burst.
fn numbered(tokens: u32, seconds: u32, share: f64) -> Limit {
    let limit = Limit::new(RateLimitBy::Admission, None, Some(tokens), share);
    limit.bursting(seconds).enforcing(true)
}

fn awaiting(tokens: u32, seconds: u32) -> Limit {
    numbered(tokens, seconds, 1.0).following()
}

fn following(tokens: u32, seconds: u32) -> Limit {
    let limit = awaiting(tokens, seconds);
    limit.turn(1, 0);
    limit
}

fn hint_of(limit: &Limit, tenant: u64, tokens: u32, now: u64) -> Option<u16> {
    let limits = std::slice::from_ref(limit);
    let refused = judge(limits, limit.enforces(), tenant, tokens, now, |_| ());
    refused.map(|no_room| no_room.retry_after_secs)
}

/// Refill multiplication may leave a fractional rounding error.
fn spent(limit: &Limit) -> f64 {
    limit.spent(NOBODY).expect("a counter").round()
}

fn bits(budget: &Budget) -> Vec<[u64; 4]> {
    let words = |amount: &Amount| {
        [
            amount.whole.get().to_bits(),
            amount.bucket.get().to_bits(),
            amount.a_micro.get().to_bits(),
            amount.stated.to_bits(),
        ]
    };
    budget.0.iter().map(words).collect()
}

/// Until the first count, the share reads as zero. Enforcement gives even zero tokens a one-second
/// wait, but no retry above the stated amount. The first count starts the counter full.
#[test]
fn until_a_first_count_a_limit_keeps_each_request_out_for_one_second() {
    let limit = awaiting(6_000, 60);
    for tokens in [0, 1, 100, 6_000] {
        assert_eq!(hint(&limit, tokens, MINUTE), Some(1), "{tokens}");
    }
    assert_eq!(hint(&limit, 6_001, MINUTE), Some(0), "over the amount");
    assert_eq!(limit.spent(NOBODY), Some(0.0), "nothing taken");
    assert_eq!(limit.counted("refused"), 5);
    assert_eq!(limit.counted("passed"), 0);
    // An hour on nothing has filled: a count ends the wait, and no refill.
    assert_eq!(hint(&limit, 1, 61 * MINUTE), Some(1));

    let counting = Limit::new(RateLimitBy::Admission, Some(60), Some(6_000), 1.0);
    let counting = counting.following();
    let mut named = None;
    let answer = counting.charge(NOBODY, 10, MINUTE, |amount| named = Some(amount));
    assert_eq!(answer, Answer::WouldRefuse);
    assert_eq!(named, Some(LimitAmount::Requests), "the first it states");
    assert_eq!(counting.counted("would-refuse"), 1);

    // At zero share, both refusals and would-refuse counts use the first stated amount.
    let refusal = |limit: &Limit| {
        let limits = std::slice::from_ref(limit);
        judge(limits, limit.enforces(), NOBODY, 10, MINUTE, |_| ())
    };
    let one_second = |amount| {
        Some(NoRoom {
            retry_after_secs: 1,
            amount: Some(amount),
        })
    };
    let both = Limit::new(RateLimitBy::Admission, Some(60), Some(6_000), 1.0);
    let both = both.enforcing(true).following();
    assert_eq!(refusal(&both), one_second(LimitAmount::Requests));
    assert_eq!(refusal(&limit), one_second(LimitAmount::Tokens));
    let kind = Limit::new(RateLimitBy::Admission, None, None, 1.0);
    let kind = kind.with_kinds([None, Some(100), None, None], 1.0);
    let kind = kind.enforcing(true).following();
    assert_eq!(refusal(&kind), one_second(LimitAmount::UncachedTokens));

    limit.turn(2, 62 * MINUTE);
    assert_eq!(hint(&limit, 3_000, 62 * MINUTE), None, "a full counter");
    assert_eq!(hint(&limit, 1, 62 * MINUTE), Some(1));
}

/// Each amount must match direct division by host count bit for bit, with `SLACK` even at one host.
#[test]
fn a_turn_states_each_amount_over_the_count_itself() {
    let built = || {
        let limit = Limit::new(RateLimitBy::Tenant, Some(90), Some(60_000), 1.0);
        limit
            .with_kinds([Some(700), None, Some(11), Some(5_000)], 1.0)
            .bursting(7)
    };
    let limit = built().following();
    assert!(limit.follows());
    for hosts in [2_u32, 3, 7, 1, 64, 5, 1] {
        limit.turn(hosts, 0);
        for amount in &limit.budget.0 {
            let whole = amount.stated / f64::from(hosts) * SLACK;
            let numbers = [
                (amount.whole.get(), whole),
                (
                    amount.bucket.get(),
                    amount.stated * 7.0 / (MINUTE_SECS * f64::from(hosts)) * SLACK,
                ),
                (amount.a_micro.get(), whole / MINUTE_MICROS),
            ];
            for (read, stated) in numbers {
                assert_eq!(read.to_bits(), stated.to_bits(), "{hosts} hosts");
            }
        }
        if hosts == 1 {
            let slacked = |[whole, bucket, _, stated]: [u64; 4]| {
                let whole = f64::from_bits(whole) * SLACK;
                let bucket = f64::from_bits(bucket) * SLACK;
                let moved = [whole, bucket, whole / MINUTE_MICROS];
                let [whole, bucket, a_micro] = moved.map(f64::to_bits);
                [whole, bucket, a_micro, stated]
            };
            let alone = bits(&built().budget).into_iter().map(slacked);
            assert_eq!(bits(&limit.budget), alone.collect::<Vec<_>>());
        }
    }
}

#[test]
fn an_amount_that_the_count_divides_whole_holds_that_whole_number() {
    let limit = Limit::new(RateLimitBy::Admission, Some(98), None, 1.0);
    let limit = limit.enforcing(true).following();
    limit.turn(49, 0);
    let whole = limit.budget.0[0].whole.get();
    assert_eq!(whole.to_bits(), (2.0 * SLACK).to_bits());
    assert_eq!(hint(&limit, 10, MINUTE), None);
    assert_eq!(hint(&limit, 10, MINUTE), None, "the second of two");
    assert!(hint(&limit, 10, MINUTE).is_some(), "and no third");
}

/// Both short bursts give exactly two requests per host before slack.
#[test]
fn a_bucket_that_the_count_divides_whole_holds_that_whole_number() {
    for (requests, seconds, hosts) in [(24_u32, 55_u32, 11_u32), (120, 11, 11)] {
        let limit = Limit::new(RateLimitBy::Admission, Some(requests), None, 1.0);
        let limit = limit.bursting(seconds).enforcing(true).following();
        limit.turn(hosts, 0);
        let bucket = limit.budget.0[0].bucket.get();
        assert_eq!(
            bucket.to_bits(),
            (2.0 * SLACK).to_bits(),
            "{requests} a minute"
        );
        assert_eq!(hint(&limit, 10, MINUTE), None);
        assert_eq!(hint(&limit, 10, MINUTE), None, "the second of two");
        assert!(hint(&limit, 10, MINUTE).is_some(), "and no third");
    }
}

/// At 2/7 requests per second, the six-second bucket holds 12/7 requests. Neither is exact in
/// binary. Without bucket slack the second request would get a two-second hint and fail at one.
#[test]
fn a_request_has_room_at_the_exact_instant_its_refill_ends() {
    let among_seven = |seconds: u32| {
        let limit = Limit::new(RateLimitBy::Admission, Some(120), None, 1.0);
        let limit = limit.bursting(seconds).enforcing(true).following();
        limit.turn(7, 0);
        limit
    };
    let instants = |first: u64| (0..40).map(move |turn| first + turn * 7 * SECOND / 2);

    let short = among_seven(6);
    assert_eq!(hint(&short, 10, MINUTE), None);
    assert_eq!(hint(&short, 10, MINUTE), Some(1), "one second, exactly");
    for instant in instants(MINUTE + SECOND) {
        assert_eq!(
            hint(&short, 10, instant - 1),
            Some(1),
            "a microsecond ahead"
        );
        assert_eq!(hint(&short, 10, instant), None, "at {instant}");
        assert_eq!(hint(&short, 10, instant), Some(4), "three and a half");
    }

    let minute = among_seven(60);
    for request in 1..=17 {
        assert_eq!(hint(&minute, 10, MINUTE), None, "request {request}");
    }
    assert_eq!(hint(&minute, 10, MINUTE), Some(3), "three seconds, exactly");
    for instant in instants(MINUTE + 3 * SECOND) {
        assert_eq!(
            hint(&minute, 10, instant - 1),
            Some(1),
            "a microsecond ahead"
        );
        assert_eq!(hint(&minute, 10, instant), None, "at {instant}");
        assert_eq!(hint(&minute, 10, instant), Some(4), "three and a half");
    }
}

/// Over the bucket but within the stated amount, the request needs a full counter.
#[test]
fn a_request_over_its_bucket_has_room_at_the_exact_instant_its_counter_is_full() {
    let among_seven = awaiting(60_000, 6);
    among_seven.turn(7, 0);
    let due = MINUTE + 7 * SECOND;
    assert_eq!(hint(&among_seven, 1_000, MINUTE), None, "a full counter");
    assert_eq!(hint(&among_seven, 1_000, MINUTE), Some(7), "exactly");
    assert_eq!(hint(&among_seven, 1_000, due - 1), Some(1), "too soon");
    assert_eq!(hint(&among_seven, 1_000, due), None, "at its instant");

    let one_host = awaiting(100, 2);
    one_host.turn(1, 0);
    let due = MINUTE + 3 * SECOND;
    assert_eq!(hint(&one_host, 5, MINUTE), None, "a full counter");
    assert_eq!(hint(&one_host, 5, MINUTE), Some(3), "exactly");
    assert_eq!(hint(&one_host, 5, due - 1), Some(1), "too soon");
    assert_eq!(hint(&one_host, 5, due), None, "at its instant");
}

#[test]
fn a_limit_awaiting_its_first_count_defers_the_whole_refusal() {
    let limit = awaiting(60_000, 60);
    let limits = std::slice::from_ref(&limit);
    let look = |tokens: u32| look_ahead(limits, NOBODY, tokens, MINUTE);
    assert_eq!(look(1), None);
    assert_eq!(look(60_001), None, "whatever it asks");
    assert_eq!(limit.counted("refused"), 0);
    limit.turn(2, 0);
    assert_eq!(look(30_000), None);
    assert_eq!(hint(&limit, 30_000, MINUTE), None);
    assert_eq!(look(1).expect("spent").amount, Some(LimitAmount::Tokens));

    let spent = Limit::new(RateLimitBy::Admission, Some(1), None, 1.0);
    let spent = spent.enforcing(true);
    assert_eq!(hint(&spent, 0, MINUTE), None, "the minute's one request");
    let only = std::slice::from_ref(&spent);
    assert!(look_ahead(only, NOBODY, 1, MINUTE).is_some());
    let list = [spent, awaiting(60_000, 60)];
    assert_eq!(look_ahead(&list, NOBODY, 1, MINUTE), None);
    assert_eq!(list[0].counted("refused"), 1, "no second count");
}

/// Slack must preserve the integer floor for every burst duration.
#[test]
fn a_bucket_among_hosts_holds_no_whole_request_over_its_part() {
    let stated = [1_u32, 6, 98, 120, 1_000, 65_537, u32::MAX];
    let counts = [1_u32, 2, 3, 7, 11, 49, 64, 1_000, 65_537, u32::MAX];
    for (requests, hosts) in stated.into_iter().flat_map(|a| counts.map(|b| (a, b))) {
        let mut amounts = [None; AMOUNTS.len()];
        amounts[0] = Some(requests);
        let built = Budget::of(amounts, 1.0);
        for seconds in 1..=60_u32 {
            let bucket = built.among(hosts, seconds).0[0].bucket.get();
            let (sixtieths, over) = if seconds < 60 {
                (
                    u64::from(requests) * u64::from(seconds),
                    60 * u64::from(hosts),
                )
            } else {
                (u64::from(requests), u64::from(hosts))
            };
            // Each whole number here is under 2^53: a float holds it.
            let (whole, sixtieths, over) =
                ((sixtieths / over) as f64, sixtieths as f64, over as f64);
            let case = (requests, hosts, seconds);
            assert_eq!(bucket.floor(), whole, "its whole part: {case:?}");
            assert!(bucket * over > sixtieths, "its slack: {case:?}");
        }
    }
}

#[test]
fn a_limit_under_a_written_share_never_turns() {
    let limit = numbered(60_000, 60, 0.5);
    assert!(!limit.follows());
    let built = bits(&limit.budget);
    limit.turn(8, MINUTE);
    assert_eq!(bits(&limit.budget), built);
    assert_eq!(hint(&limit, 30_000, MINUTE), None, "a half of the amount");
}

#[test]
fn a_turn_settles_each_counter_by_the_amounts_that_stood() {
    let limit = following(6_000, 60);
    assert_eq!(hint(&limit, 6_000, MINUTE), None);
    assert_eq!(spent(&limit), 6_000.0);
    limit.turn(2, MINUTE + 30 * SECOND);
    assert_eq!(spent(&limit), 3_000.0, "paid at the old rate");
    assert_eq!(hint(&limit, 0, 2 * MINUTE), None);
    assert_eq!(spent(&limit), 1_500.0, "paid at the new rate");
}

/// At four hosts, refilling 1,500 excess tokens plus 100 more takes 64 seconds at 25 per second.
#[test]
fn a_smaller_part_refuses_until_the_refill_has_paid_and_a_larger_one_opens_at_once() {
    let limit = following(6_000, 60);
    assert_eq!(hint(&limit, 3_000, MINUTE), None);
    limit.turn(4, MINUTE);
    assert_eq!(hint(&limit, 100, MINUTE), Some(64));
    let paid = MINUTE + 65 * SECOND;
    let other = following(6_000, 60);
    assert_eq!(hint(&other, 3_000, MINUTE), None);
    other.turn(4, MINUTE);
    assert_eq!(hint(&other, 100, paid), None, "the refill has paid");
    limit.turn(1, MINUTE);
    assert_eq!(hint(&limit, 100, MINUTE), None, "a larger part, at once");
}

/// From four hosts up, 2,000 exceeds the host's share but stays within the stated minute.
#[test]
fn a_count_that_moves_under_traffic_refuses_no_request_for_good() {
    let limit = following(6_000, 20);
    let mut now = MINUTE;
    for (round, hosts) in [1_u32, 2, 4, 8, 3, 16, 1, 5, 2, 64, 1]
        .into_iter()
        .cycle()
        .take(44)
        .enumerate()
    {
        limit.turn(hosts, now);
        if let Some(wait) = hint(&limit, 2_000, now) {
            assert_ne!(wait, 0, "round {round}, {hosts} hosts: no retry helps");
            now += (u64::from(wait) + 1) * SECOND;
            assert_eq!(
                hint(&limit, 2_000, now),
                None,
                "round {round}, {hosts} hosts: behind its wait"
            );
        }
        for _ in 0..7 {
            now += SECOND;
            let _ = hint(&limit, 50, now);
        }
    }
    assert_eq!(limit.counted("no-tenant"), 0);
    assert!(limit.counted("passed") >= 44, "each large request passed");
}

/// A turn drops fully refilled tenant counters just as a sweep does.
#[test]
fn a_table_by_tenant_keeps_what_each_tenant_spent_across_a_turn() {
    let limit = Limit::new(RateLimitBy::Tenant, None, Some(6_000), 1.0);
    let limit = limit.enforcing(true).following();
    limit.turn(1, 0);
    let (busy, idle) = (tenant(1), tenant(2));
    assert_eq!(hint_of(&limit, busy, 5_000, MINUTE), None);
    assert_eq!(hint_of(&limit, idle, 10, MINUTE), None);
    assert_eq!(limit.held(), 2);
    let turned = MINUTE + 30 * SECOND;
    limit.turn(2, turned);
    assert_eq!(limit.held(), 1, "the full counter is dropped");
    assert_eq!(hint_of(&limit, busy, 900, turned), None);
    assert!(hint_of(&limit, busy, 200, turned).is_some());
}

/// The first count gives each tenant its full share.
#[test]
fn a_table_by_tenant_awaits_a_first_count_and_keeps_no_counter() {
    let limit = Limit::new(RateLimitBy::Tenant, None, Some(6_000), 1.0);
    let limit = limit.enforcing(true).following();
    for of in [tenant(1), tenant(2), tenant(1)] {
        assert_eq!(hint_of(&limit, of, 10, MINUTE), Some(1));
    }
    assert_eq!(limit.held(), 0, "a refusal leaves no counter");
    limit.turn(2, MINUTE);
    assert_eq!(hint_of(&limit, tenant(1), 3_000, MINUTE), None);
    assert_eq!(hint_of(&limit, tenant(2), 3_000, MINUTE), None);
    assert_eq!(limit.held(), 2);
}

/// Under the counter lock, a judgment must see the amount, bucket and refill from one turn.
#[test]
fn a_read_beside_a_turn_reads_one_budget() {
    // Told a count ahead of the two threads: no read meets the wait.
    let limit = following(60_000, 6);
    let stop = AtomicBool::new(false);
    thread::scope(|scope| {
        scope.spawn(|| {
            for round in 0..200_000_u32 {
                limit.turn(if round % 2 == 0 { 2 } else { 1 }, 0);
            }
            stop.store(true, Relaxed);
        });
        scope.spawn(|| {
            let of = |hosts: u32| {
                let twin = following(60_000, 6);
                twin.turn(hosts, 0);
                bits(&twin.budget)[1]
            };
            let (whole, half) = (of(1), of(2));
            // One read at the least: the writer may end ahead of the first.
            loop {
                let read = limit.locked(|| bits(&limit.budget)[1]);
                assert!(read == whole || read == half, "{read:?}");
                if stop.load(Relaxed) {
                    break;
                }
            }
        });
    });
}
