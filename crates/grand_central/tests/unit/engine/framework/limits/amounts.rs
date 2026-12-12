//! The cases of the amount a refusal names: the first amount with no
//! room, in the order a limit tests its amounts, among the limits that
//! refuse; and a limit's counts of the requests it refused, and would
//! refuse, by that amount.

use std::{cell::RefCell, thread};

use super::*;

/// A limit by `by` in `enforce`, of `requests` requests and `tokens`
/// tokens a minute, in a host that holds the whole of them.
fn enforcing(by: RateLimitBy, requests: Option<u32>, tokens: Option<u32>) -> Limit {
    Limit::new(by, requests, tokens, 1.0).enforcing(true)
}

/// The refusal that the limits of `limits` answer one request
/// ([`judge`]), under the word the engine keeps of a list: whether a limit
/// of it enforces. `None` for a request that goes on.
fn refused(limits: &[Limit], tenant: u64, tokens: u32, now: u64) -> Option<NoRoom> {
    let enforces = limits.iter().any(Limit::enforces);
    judge(limits, enforces, tenant, tokens, now, |_| ())
}

/// The amount that the refusal of one request names; `None` for a request
/// that goes on.
fn lacking(limits: &[Limit], tenant: u64, tokens: u32, now: u64) -> Option<LimitAmount> {
    let no_room = refused(limits, tenant, tokens, now)?;
    Some(no_room.amount.expect("a refusal names an amount"))
}

/// The rows by amount that `limit` tells under `answer`, in the refusal's
/// order; `None` for a result that is not told by amount.
fn rows(limit: &Limit, answer: Answer) -> Option<Vec<(LimitAmount, u64)>> {
    let rows = limit.read().by_amount(answer as usize);
    rows.map(Iterator::collect)
}

/// A limit counts by an amount's place among those a counter can lack,
/// and that place is the amount's own number, in a refusal's order. A
/// limit that states no kind keeps the first two.
#[test]
fn an_amount_is_counted_at_its_place_in_the_refusals_order() {
    for (place, amount) in AMOUNTS.into_iter().enumerate() {
        assert_eq!(amount as usize, place, "{amount:?}");
    }
    let order = [
        LimitAmount::Requests,
        LimitAmount::Tokens,
        LimitAmount::OutputTokens,
        LimitAmount::UncachedTokens,
        LimitAmount::CachedTokens,
        LimitAmount::InputTokens,
    ];
    assert_eq!(AMOUNTS, order);
    assert!(order.is_sorted(), "the order a refusal names them in");
    assert_eq!((PLAIN, EVERY), (2, 6));
}

/// A refusal names the amount that had no room for its request: the
/// tokens where the requests have room, and the requests where they have
/// none, whatever the tokens say. The limit counts each refusal under the
/// amount it named.
#[test]
fn a_refusal_names_the_first_amount_with_no_room() {
    // Two requests and a hundred tokens a minute.
    let limits = [enforcing(RateLimitBy::Admission, Some(2), Some(100))];
    assert_eq!(lacking(&limits, NOBODY, 60, MINUTE), None);
    assert_eq!(
        lacking(&limits, NOBODY, 60, MINUTE),
        Some(LimitAmount::Tokens),
        "one request is left, and forty tokens"
    );
    assert_eq!(lacking(&limits, NOBODY, 10, MINUTE), None);
    assert_eq!(
        lacking(&limits, NOBODY, 10, MINUTE),
        Some(LimitAmount::Requests),
        "thirty tokens are left, and no request"
    );
    assert_eq!(
        lacking(&limits, NOBODY, 60, MINUTE),
        Some(LimitAmount::Requests),
        "neither has room: the first in the order"
    );
    let counts = limits[0].read();
    assert_eq!(counts.results, [2, 3, 0, 0, 0]);
    assert_eq!(
        counts.refused,
        [2, 1, 0, 0, 0, 0],
        "twice by requests, once by tokens"
    );
    assert_eq!(counts.would_refuse, [0, 0, 0, 0, 0, 0]);
}

/// A request that asks more than a whole budget is refused with no retry,
/// and its refusal names that budget's amount. So does the refusal of a
/// tenant that the limit never counted: the tenant takes no counter, and
/// the limit counts the refusal.
#[test]
fn a_request_no_retry_helps_names_its_amount() {
    let by_admission = [enforcing(RateLimitBy::Admission, Some(10), Some(100))];
    assert_eq!(
        refused(&by_admission, NOBODY, 101, MINUTE),
        Some(NoRoom {
            retry_after_secs: 0,
            amount: Some(LimitAmount::Tokens)
        })
    );
    let by_tenant = [enforcing(RateLimitBy::Tenant, None, Some(100))];
    assert_eq!(
        refused(&by_tenant, tenant(1), 101, MINUTE),
        Some(NoRoom {
            retry_after_secs: 0,
            amount: Some(LimitAmount::Tokens)
        })
    );
    let counts = by_tenant[0].read();
    assert_eq!((counts.refused, counts.counters), ([0, 1, 0, 0, 0, 0], 0));
}

/// Where several limits refuse one request, its refusal names the first
/// amount in the refusal's order among them, wherever each limit stands
/// in the list. Each limit counts the request under its own amount, and
/// a limit that had room counts nothing.
#[test]
fn several_limits_name_the_first_amount_in_the_order_whatever_their_place() {
    for tokens_first in [true, false] {
        // A hundred tokens a minute for the admission, and one request a
        // minute for each tenant.
        let of_tokens = enforcing(RateLimitBy::Admission, None, Some(100));
        let of_requests = enforcing(RateLimitBy::Tenant, Some(1), None);
        let (limits, tokens_at) = if tokens_first {
            ([of_tokens, of_requests], 0)
        } else {
            ([of_requests, of_tokens], 1)
        };
        let (a, b) = (tenant(1), tenant(2));
        assert_eq!(lacking(&limits, a, 90, MINUTE), None);
        // The admission lacks ten tokens, and the tenant its one request.
        assert_eq!(
            lacking(&limits, a, 20, MINUTE),
            Some(LimitAmount::Requests),
            "the tokens' limit first: {tokens_first}"
        );
        assert_eq!(limits[tokens_at].read().refused, [0, 1, 0, 0, 0, 0]);
        assert_eq!(limits[1 - tokens_at].read().refused, [1, 0, 0, 0, 0, 0]);
        // Another tenant has its request left: the tokens alone lack.
        assert_eq!(lacking(&limits, b, 20, MINUTE), Some(LimitAmount::Tokens));
        assert_eq!(limits[tokens_at].read().refused, [0, 2, 0, 0, 0, 0]);
        assert_eq!(
            limits[1 - tokens_at].read().refused,
            [1, 0, 0, 0, 0, 0],
            "the tenant's limit had room for it"
        );
    }
}

/// The judge that keeps the word of a charge names the amount as the
/// other does.
#[test]
fn the_judge_that_marks_names_the_amount_too() {
    let limits = [
        enforcing(RateLimitBy::Admission, None, Some(100)),
        enforcing(RateLimitBy::Admission, Some(1), None),
    ];
    assert_eq!(judge_marking(&limits, NOBODY, 90, MINUTE, |_| ()), Ok(0b11));
    assert_eq!(
        judge_marking(&limits, NOBODY, 20, MINUTE, |_| ()).map_err(|no_room| no_room.amount),
        Err(Some(LimitAmount::Requests))
    );
    assert_eq!(limits[0].read().refused, [0, 1, 0, 0, 0, 0]);
    assert_eq!(limits[1].read().refused, [1, 0, 0, 0, 0, 0]);
}

/// A limit that does not enforce counts the request it would refuse under
/// the first amount with no room: where it judges alone, and where it
/// looks at a request that another limit refused. Its amount is not the
/// refusal's: it refuses nothing.
#[test]
fn a_limit_that_does_not_enforce_counts_what_it_would_refuse_by_amount() {
    // Two requests and a hundred tokens a minute, counted alone.
    let limit = Limit::new(RateLimitBy::Admission, Some(2), Some(100), 1.0);
    let answers = [(60, Answer::Passed), (60, Answer::WouldRefuse)];
    for (tokens, answer) in answers.into_iter().chain([(10, Answer::Passed)]) {
        assert_eq!(limit.charge(NOBODY, tokens, MINUTE, |_| ()), answer);
    }
    assert_eq!(
        limit.charge(NOBODY, 10, MINUTE, |_| ()),
        Answer::WouldRefuse
    );
    let counts = limit.read();
    assert_eq!(counts.results, [2, 0, 2, 0, 0]);
    assert_eq!(
        counts.would_refuse,
        [1, 1, 0, 0, 0, 0],
        "once by each amount"
    );
    assert_eq!(counts.refused, [0, 0, 0, 0, 0, 0]);

    // One request a minute is enforced, and fifty tokens a tenant are
    // counted.
    let limits = [
        enforcing(RateLimitBy::Admission, Some(1), None),
        Limit::new(RateLimitBy::Tenant, None, Some(50), 1.0),
    ];
    let a = tenant(1);
    assert_eq!(lacking(&limits, a, 40, MINUTE), None);
    assert_eq!(
        lacking(&limits, a, 40, MINUTE),
        Some(LimitAmount::Requests),
        "the limit that enforces refuses, and the other names nothing"
    );
    assert_eq!(
        limits[1].read().would_refuse,
        [0, 1, 0, 0, 0, 0],
        "ten tokens are left"
    );
    assert_eq!(lacking(&limits, a, 5, MINUTE), Some(LimitAmount::Requests));
    assert_eq!(
        limits[1].read().would_refuse,
        [0, 1, 0, 0, 0, 0],
        "it has room for five tokens"
    );
    // A tenant that the counted limit never saw has its whole budget, and
    // none for more than that.
    assert_eq!(
        lacking(&limits, tenant(2), 51, MINUTE),
        Some(LimitAmount::Requests)
    );
    assert_eq!(limits[1].read().would_refuse, [0, 2, 0, 0, 0, 0]);
    assert_eq!(limits[1].read().counters, 1, "a look takes no counter");
}

/// A limit that does not enforce tells the amount it would refuse a
/// request by, where the request goes on: once for each such limit, by
/// each judge. A request it has room for tells nothing, and a limit by
/// tenant tells nothing of a request that states no tenant. Neither does a
/// request that a limit in `enforce` refuses: the limit that looks at it
/// counts it, and the refusal names its own amount.
#[test]
fn a_limit_that_does_not_enforce_tells_the_amount_it_would_refuse_by() {
    let told = RefCell::new(Vec::new());
    let tell = |amount| told.borrow_mut().push(amount);
    // Two requests and a hundred tokens a minute, counted alone, by
    // admission and by tenant.
    let limits = [
        Limit::new(RateLimitBy::Admission, Some(2), Some(100), 1.0),
        Limit::new(RateLimitBy::Tenant, Some(2), Some(100), 1.0),
    ];
    let a = tenant(1);
    assert_eq!(judge(&limits, false, a, 60, MINUTE, tell), None);
    assert!(told.take().is_empty(), "each limit has room");
    assert_eq!(judge(&limits, false, a, 60, MINUTE, tell), None);
    assert_eq!(told.take(), [LimitAmount::Tokens; 2], "once a limit");
    // Each limit took one request and sixty tokens: ten more pass, and
    // the request behind them lacks a request in each.
    assert_eq!(judge_marking(&limits, a, 10, MINUTE, tell), Ok(0b11));
    assert!(told.take().is_empty(), "room for ten tokens more");
    assert_eq!(judge_marking(&limits, a, 10, MINUTE, tell), Ok(0));
    assert_eq!(told.take(), [LimitAmount::Requests; 2]);
    let held = Held::of(10, 0);
    assert_eq!(judge_estimated(&limits, a, held, MINUTE, tell), Ok(0));
    assert_eq!(told.take(), [LimitAmount::Requests; 2]);
    assert_eq!(judge(&limits, false, NOBODY, 10, MINUTE, tell), None);
    assert_eq!(told.take(), [LimitAmount::Requests], "no tenant stated");

    // One request a minute is enforced, and one is counted.
    let limits = [
        enforcing(RateLimitBy::Admission, Some(1), None),
        Limit::new(RateLimitBy::Admission, Some(1), None, 1.0),
    ];
    assert_eq!(judge(&limits, true, NOBODY, 0, MINUTE, tell), None);
    let refused = judge(&limits, true, NOBODY, 0, MINUTE, tell);
    assert!(refused.is_some(), "the limit that enforces refuses");
    assert!(told.take().is_empty(), "a refused request tells nothing");
    assert_eq!(limits[1].read().would_refuse, [1, 0, 0, 0, 0, 0]);
}

/// The requests of many threads are each counted once under one amount,
/// over a tenants' table of many locks: the counts by amount sum to the
/// result's count.
#[test]
fn the_counts_by_amount_sum_to_the_results_count_over_every_lock() {
    // One request a minute for each tenant: each tenant's second request
    // lacks a request, and none lacks a token.
    let limits = [enforcing(RateLimitBy::Tenant, Some(1), Some(1_000))];
    thread::scope(|scope| {
        for worker in 0..8_u64 {
            let limits = &limits;
            scope.spawn(move || {
                for number in 0..100 {
                    let _ = refused(limits, tenant(worker * 100 + number), 1, MINUTE);
                    let _ = refused(limits, tenant(worker * 100 + number), 1, MINUTE);
                }
            });
        }
    });
    let counts = limits[0].read();
    assert_eq!(counts.results, [800, 800, 0, 0, 0]);
    assert_eq!(counts.refused, [800, 0, 0, 0, 0, 0]);
}

/// A limit's rows by amount are those of the amounts it states, in the
/// refusal's order, under a refusal's two results. No other result is
/// told by amount.
#[test]
fn the_rows_by_amount_are_those_of_the_amounts_a_limit_states() {
    let both = Limit::new(RateLimitBy::Admission, Some(1), Some(10), 1.0);
    let of_requests = Limit::new(RateLimitBy::Admission, Some(1), None, 1.0);
    let of_tokens = Limit::new(RateLimitBy::Tenant, None, Some(10), 1.0);
    for answer in [Answer::Refused, Answer::WouldRefuse] {
        assert_eq!(
            rows(&both, answer),
            Some(vec![(LimitAmount::Requests, 0), (LimitAmount::Tokens, 0)])
        );
        assert_eq!(
            rows(&of_requests, answer),
            Some(vec![(LimitAmount::Requests, 0)])
        );
        assert_eq!(
            rows(&of_tokens, answer),
            Some(vec![(LimitAmount::Tokens, 0)])
        );
    }
    for answer in [Answer::Passed, Answer::NoTenant, Answer::PastBound] {
        assert_eq!(rows(&both, answer), None, "{answer:?}");
    }
    // A request over the tokens alone: the row of the tokens counts it.
    assert_eq!(both.charge(NOBODY, 11, MINUTE, |_| ()), Answer::WouldRefuse);
    assert_eq!(
        rows(&both, Answer::WouldRefuse),
        Some(vec![(LimitAmount::Requests, 0), (LimitAmount::Tokens, 1)])
    );
}

/// A limit that takes over another's counts keeps the row of an amount
/// that the other counted, where it states that amount no more: a count
/// that a scrape has read never leaves the series. An amount that it
/// neither states nor holds a count under has no row.
#[test]
fn a_successor_keeps_the_row_of_an_amount_it_states_no_more() {
    // One request a minute, with no word of tokens: the second lacks one.
    let standing = [enforcing(RateLimitBy::Admission, Some(1), None)];
    assert_eq!(lacking(&standing, NOBODY, 10, MINUTE), None);
    assert_eq!(
        lacking(&standing, NOBODY, 10, MINUTE),
        Some(LimitAmount::Requests)
    );
    // The limit at its place under the next document states tokens alone.
    let next = enforcing(RateLimitBy::Admission, None, Some(100));
    next.succeed(&standing[0]);
    assert_eq!(
        rows(&next, Answer::Refused),
        Some(vec![(LimitAmount::Requests, 1), (LimitAmount::Tokens, 0)]),
        "the requests' row stays, with its count"
    );
    assert_eq!(
        rows(&next, Answer::WouldRefuse),
        Some(vec![(LimitAmount::Tokens, 0)]),
        "no count stands under the requests there"
    );
}

/// A refusal names one amount, the first in the order with no room, and
/// its hint is the longest wait of every amount. So a request that finds
/// no request left, and asks more tokens than a whole budget, is refused
/// under the requests with no retry. Once a request is back, it is
/// refused under the tokens.
#[test]
fn a_refusal_no_retry_helps_names_the_first_amount_all_the_same() {
    let no_retry = |amount| {
        Some(NoRoom {
            retry_after_secs: 0,
            amount: Some(amount),
        })
    };
    // One request and a hundred tokens a minute.
    let limits = [enforcing(RateLimitBy::Admission, Some(1), Some(100))];
    assert_eq!(lacking(&limits, NOBODY, 10, MINUTE), None);
    assert_eq!(
        refused(&limits, NOBODY, 101, MINUTE),
        no_retry(LimitAmount::Requests)
    );
    assert_eq!(
        refused(&limits, NOBODY, 101, 2 * MINUTE),
        no_retry(LimitAmount::Tokens),
        "a minute later the request is back"
    );
}
