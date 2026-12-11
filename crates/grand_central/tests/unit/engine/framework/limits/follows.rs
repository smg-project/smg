//! The cases of a limit whose host's share follows the count of hosts that
//! decide alone (`share: auto`). Until a first count its share reads as 0:
//! it keeps each request out for one second, and takes nothing. A turn
//! states each amount over the count itself, and settles its counters
//! first by the amounts that stood. A counter keeps what was
//! spent, so a count that moves refuses no request for good. A limit
//! under a share that its document writes as a number never turns.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use super::{at_default::hint, *};

/// A limit by admission in `enforce` of `tokens` tokens a minute under
/// `seconds` of burst, as a document builds it at `share`.
fn numbered(tokens: u32, seconds: u32, share: f64) -> Limit {
    let limit = Limit::new(RateLimitBy::Admission, None, Some(tokens), share);
    limit.bursting(seconds).enforcing(true)
}

/// [`numbered`] following the count of hosts, which no host stated yet.
fn awaiting(tokens: u32, seconds: u32) -> Limit {
    numbered(tokens, seconds, 1.0).following()
}

/// [`awaiting`], told a count of one host: the whole share.
fn following(tokens: u32, seconds: u32) -> Limit {
    let limit = awaiting(tokens, seconds);
    limit.turn(1, 0);
    limit
}

/// The retry hint of the limit's refusal of one request of `tokens` tokens
/// of `tenant` at `now`, and `None` where the request is charged.
fn hint_of(limit: &Limit, tenant: u64, tokens: u32, now: u64) -> Option<u16> {
    let limits = std::slice::from_ref(limit);
    let refused = judge(limits, limit.enforces(), tenant, tokens, now, |_| ());
    refused.map(|no_room| no_room.retry_after_secs)
}

/// What the one counter of a limit by admission has spent of its tokens,
/// to the whole token: a refill's product may end a bit off.
fn spent(limit: &Limit) -> f64 {
    limit.spent(NOBODY).expect("a counter").round()
}

/// The numbers of a budget's amounts, as their bits.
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

/// Until a first count the share reads as 0. The limit has room for no
/// request, of no token either, and keeps each out for one second. It
/// takes nothing, and passes nothing from a full counter. A request that
/// asks more than the amount as the limit states it is told that no retry
/// helps, as under any budget. Each is counted as refused. A limit that
/// counts alone says that it would refuse, under the first amount that it
/// states, and a refusal names that amount too. The first count opens the
/// limit with its counter full.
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

    // A refusal names the first amount that its limit states, in the
    // order a refusal names them: the requests ahead of the tokens, and
    // the tokens where the limit states no requests.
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
    // A limit that states a kind alone names that kind.
    let kind = Limit::new(RateLimitBy::Admission, None, None, 1.0);
    let kind = kind.with_kinds([None, Some(100), None, None], 1.0);
    let kind = kind.enforcing(true).following();
    assert_eq!(refusal(&kind), one_second(LimitAmount::UncachedTokens));

    limit.turn(2, 62 * MINUTE);
    assert_eq!(hint(&limit, 3_000, 62 * MINUTE), None, "a full counter");
    assert_eq!(hint(&limit, 1, 62 * MINUTE), Some(1));
}

/// A turn states each amount over the count itself, to the bit: each
/// amount, each bucket under the limit's seconds of burst, and a kind's
/// budget too, each with the slack of a budget among hosts. A bucket's
/// part is the stated amount times the seconds, over sixty times the
/// count, and the refill is the minute's part with its slack, over a
/// minute. At one host they are the numbers of a limit built at the whole
/// share, with that slack.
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

/// An amount that the count divides whole holds that whole number. 98
/// requests a minute among 49 hosts are two a host: a full counter takes
/// two requests in one instant, and no third.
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

/// A bucket of a whole count holds that count under a short burst too.
/// 24 requests a minute under 55 seconds of burst are 22 a bucket, and
/// two a host among 11: a full counter takes two requests in one instant,
/// and no third. So does one of 120 a minute under 11 seconds among 11
/// hosts.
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

/// A request has room at the exact instant its refill ends, and a refusal
/// says the exact seconds. 120 requests a minute among 7 hosts are 2 over
/// 7 a second, and 12 over 7 a bucket under 6 seconds of burst: no float
/// holds either. The second request has room one second behind the first,
/// and each one behind it three and a half seconds on: not a microsecond
/// sooner, and at that instant. Without the bucket's slack the second
/// request is told two seconds, and is refused at its instant.
///
/// A bucket of the whole minute holds 17 requests of the 120 over 7. The
/// next one is told three seconds, and has room at that instant.
#[test]
fn a_request_has_room_at_the_exact_instant_its_refill_ends() {
    let among_seven = |seconds: u32| {
        let limit = Limit::new(RateLimitBy::Admission, Some(120), None, 1.0);
        let limit = limit.bursting(seconds).enforcing(true).following();
        limit.turn(7, 0);
        limit
    };
    // The instants at which a full bucket has room for one request more,
    // from `first` on: one request is seven halves of a second's refill.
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

/// A request that asks more than its bucket has room on a full counter
/// alone, and at the exact instant its counter has filled again. 60,000
/// tokens a minute among 7 hosts under 6 seconds of burst are a bucket of
/// about 857 tokens: a request of 1,000 passes from a full counter, the
/// next is told seven seconds, and has room at that instant, not a
/// microsecond sooner. At one host, 100 tokens a minute under 2 seconds
/// of burst: a request of 5 tokens is paid in three seconds, and the next
/// is told so.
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

/// Ahead of an estimate a limit that awaits its first count says so, of
/// every request and whatever it asks. With a count it says that it has
/// room, or that an amount keeps the request out. A limit that awaits
/// answers ahead of one that keeps the request out, behind it in the
/// list too.
#[test]
fn a_look_ahead_of_an_estimate_says_that_a_limit_awaits_its_count() {
    let limit = awaiting(60_000, 60);
    let limits = std::slice::from_ref(&limit);
    let look = |tokens: u32| look_ahead(limits, NOBODY, tokens, MINUTE);
    assert_eq!(look(1), Look::Awaits);
    assert_eq!(look(60_001), Look::Awaits, "whatever it asks");
    limit.turn(2, 0);
    assert_eq!(look(30_000), Look::Room);
    assert_eq!(hint(&limit, 30_000, MINUTE), None);
    assert_eq!(look(1), Look::KeptOut, "the tokens are spent");

    let spent = Limit::new(RateLimitBy::Admission, Some(1), None, 1.0);
    let spent = spent.enforcing(true);
    assert_eq!(hint(&spent, 0, MINUTE), None, "the minute's one request");
    let only = std::slice::from_ref(&spent);
    assert_eq!(look_ahead(only, NOBODY, 1, MINUTE), Look::KeptOut);
    let list = [spent, awaiting(60_000, 60)];
    assert_eq!(look_ahead(&list, NOBODY, 1, MINUTE), Look::Awaits);
}

/// The slack of a bucket among hosts holds no whole request more: the
/// bucket's whole part is the one that whole numbers give, for the least
/// and the most that a limit states, among one host and among very many,
/// under every count of seconds.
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

/// A limit under a share that its document writes as a number never
/// follows: a turn leaves its budget as it was built.
#[test]
fn a_limit_under_a_written_share_never_turns() {
    let limit = numbered(60_000, 60, 0.5);
    assert!(!limit.follows());
    let built = bits(&limit.budget);
    limit.turn(8, MINUTE);
    assert_eq!(bits(&limit.budget), built);
    assert_eq!(hint(&limit, 30_000, MINUTE), None, "a half of the amount");
}

/// A turn settles each counter first, by the amounts that stood: the time
/// a counter idled ahead of the turn is paid at the old rate, and the time
/// behind it at the new one. One host of 6,000 tokens a minute fills 100 a
/// second. With the whole spent, thirty seconds pay 3,000 back at the
/// turn. Two hosts fill 50 a second each: thirty seconds more pay 1,500.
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

/// A smaller part can leave a counter over its new bucket: it refuses
/// until the refill has paid, and no longer. A larger part opens room at
/// once. Here a host spent 3,000 of its 6,000. At four hosts its bucket
/// holds 1,500, and a request of 100 waits for the 1,600 that stand over
/// its room, at 25 a second: 64 seconds, and passes a second behind
/// them. Back at one host the same request passes in that instant.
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

/// A count that moves up and down under traffic refuses no request for
/// good. A request of 2,000 tokens is no larger than the amount that the
/// limit states, 6,000 a minute, and larger than a host's part from four
/// hosts on. At each count it either passes or is told a wait above zero,
/// never the hint that no retry helps, and it passes once that wait is
/// over. Smaller requests go on between the turns.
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
        // The traffic between two turns: a request of 50 each second.
        for _ in 0..7 {
            now += SECOND;
            let _ = hint(&limit, 50, now);
        }
    }
    // The limit counted each request once: a refusal took nothing.
    assert_eq!(limit.counted("no-tenant"), 0);
    assert!(limit.counted("passed") >= 44, "each large request passed");
}

/// A table by tenant turns as the one counter does: a tenant's counter
/// keeps what it spent across a turn, and a full one is dropped as the
/// upkeep's pass drops it.
#[test]
fn a_table_by_tenant_keeps_what_each_tenant_spent_across_a_turn() {
    let limit = Limit::new(RateLimitBy::Tenant, None, Some(6_000), 1.0);
    let limit = limit.enforcing(true).following();
    limit.turn(1, 0);
    let (busy, idle) = (tenant(1), tenant(2));
    assert_eq!(hint_of(&limit, busy, 5_000, MINUTE), None);
    assert_eq!(hint_of(&limit, idle, 10, MINUTE), None);
    assert_eq!(limit.held(), 2);
    // Thirty seconds on, the turn pays each counter 100 a second: the
    // idle tenant's is full again, and the busy one's holds 2,000.
    let turned = MINUTE + 30 * SECOND;
    limit.turn(2, turned);
    assert_eq!(limit.held(), 1, "the full counter is dropped");
    // At two hosts the bucket holds 3,000: the busy tenant has room for
    // 900 more, and for no 200 behind them.
    assert_eq!(hint_of(&limit, busy, 900, turned), None);
    assert!(hint_of(&limit, busy, 200, turned).is_some());
}

/// A table by tenant awaits a first count as the one counter does: each
/// tenant's request is kept out for one second, and a refusal leaves no
/// counter behind. The first count opens each tenant's part, full.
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

/// One judgment reads one budget: while a writer turns the limit between
/// two counts, every read under the limit's counter's lock, where a
/// judgment reads, finds the three numbers of an amount as one turn left
/// them.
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
            // The numbers that a twin limit's own turn leaves at each count.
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
