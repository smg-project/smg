//! The cases of the amount a refusal names. Each limit counts a refusal
//! under its first amount with no room.

use std::thread;

use super::*;

/// The amount a refusal names, or `None` for a request that goes on.
fn lacking(limits: &[Limit], tenant: u64, tokens: u32, now: u64) -> Option<LimitAmount> {
    let no_room = judge(limits, tenant, tokens, now)?;
    Some(no_room.amount.expect("a refusal names an amount"))
}

/// The rows by amount that `limit` tells for the result at `place`.
fn rows(limit: &Limit, place: usize) -> Option<Vec<(LimitAmount, u64)>> {
    limit.read().by_amount(place).map(Iterator::collect)
}

/// A limit counts by an amount's place among those a counter can lack,
/// and that place is the amount's own number, in a refusal's order. A
/// limit with no output budget keeps the first two.
#[test]
fn an_amount_is_counted_at_its_place_in_the_refusals_order() {
    for (place, amount) in AMOUNTS.into_iter().enumerate() {
        assert_eq!(amount as usize, place, "{amount:?}");
    }
    let order = [
        LimitAmount::Requests,
        LimitAmount::Tokens,
        LimitAmount::OutputTokens,
    ];
    assert_eq!(AMOUNTS, order);
    assert!(order.is_sorted(), "the order a refusal names them in");
    assert_eq!((PLAIN, EVERY), (2, 3));
}

/// A refusal names the amount that had no room for its request: the
/// tokens where the requests have room, and the requests where they have
/// none, whatever the tokens say. The limit counts each refusal under the
/// amount it named.
#[test]
fn a_refusal_names_the_first_amount_with_no_room() {
    // Two requests and a hundred tokens a minute.
    let limits = [Limit::new([Some(2), Some(100), None], 1.0)];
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
    assert_eq!(counts.results, [2, 3, 0]);
    assert_eq!(
        counts.refused,
        [2, 1, 0],
        "twice by requests, once by tokens"
    );
}

/// A request that asks more than a whole budget is refused with no retry,
/// and its refusal names that budget's amount. So does the refusal of a
/// tenant that the limit never counted: the tenant takes no counter, and
/// the limit counts the refusal.
#[test]
fn a_request_no_retry_helps_names_its_amount() {
    let limits = [Limit::new([Some(10), Some(100), None], 1.0)];
    assert_eq!(
        judge(&limits, NOBODY, 101, MINUTE),
        Some(out_of(LimitAmount::Tokens, 0))
    );
    assert_eq!(
        judge(&limits, tenant(1), 101, MINUTE),
        Some(out_of(LimitAmount::Tokens, 0))
    );
    let counts = limits[0].read();
    assert_eq!((counts.refused, counts.counters), ([0, 2, 0], 0));
}

/// Where several limits refuse one request, its refusal names the first
/// amount in the refusal's order among them, wherever each limit stands
/// in the list. Each limit counts the request under its own amount, and
/// a limit that had room counts nothing.
#[test]
fn several_limits_name_the_first_amount_in_the_order_whatever_their_place() {
    for tokens_first in [true, false] {
        // A hundred tokens and one request a minute in separate limits.
        let of_tokens = Limit::new([None, Some(100), None], 1.0);
        let of_requests = Limit::new([Some(1), None, None], 1.0);
        let (limits, tokens_at) = if tokens_first {
            ([of_tokens, of_requests], 0)
        } else {
            ([of_requests, of_tokens], 1)
        };
        assert_eq!(lacking(&limits, NOBODY, 90, MINUTE), None);
        // Ten tokens lack, and so does one request.
        assert_eq!(
            lacking(&limits, NOBODY, 20, MINUTE),
            Some(LimitAmount::Requests),
            "the tokens' limit first: {tokens_first}"
        );
        assert_eq!(limits[tokens_at].read().refused, [0, 1, 0]);
        assert_eq!(limits[1 - tokens_at].read().refused, [1, 0, 0]);
        // A new tenant has its request. Its body exceeds the whole token budget.
        assert_eq!(
            lacking(&limits, tenant(2), 101, MINUTE),
            Some(LimitAmount::Tokens)
        );
        assert_eq!(limits[tokens_at].read().refused, [0, 2, 0]);
        assert_eq!(
            limits[1 - tokens_at].read().refused,
            [1, 0, 0],
            "the requests had room for it"
        );
    }
}

/// The judge that keeps the word of a charge names the amount as the
/// other does.
#[test]
fn the_judge_that_marks_names_the_amount_too() {
    let limits = [
        Limit::new([None, Some(100), None], 1.0),
        Limit::new([Some(1), None, None], 1.0),
    ];
    assert_eq!(judge_marking(&limits, NOBODY, 90, MINUTE), Ok(0b11));
    assert_eq!(
        judge_marking(&limits, NOBODY, 20, MINUTE).map_err(|no_room| no_room.amount),
        Err(Some(LimitAmount::Requests))
    );
    assert_eq!(limits[0].read().refused, [0, 1, 0]);
    assert_eq!(limits[1].read().refused, [1, 0, 0]);
}

/// The requests of many threads are each counted once under one amount,
/// over a tenants' table of many locks: the counts by amount sum to the
/// result's count.
#[test]
fn the_counts_by_amount_sum_to_the_results_count_over_every_lock() {
    // One request a minute for each tenant: each tenant's second request
    // lacks a request, and none lacks a token.
    let limits = [Limit::new([Some(1), Some(1_000), None], 1.0)];
    thread::scope(|scope| {
        for worker in 0..8_u64 {
            let limits = &limits;
            scope.spawn(move || {
                for number in 0..100 {
                    let _ = judge(limits, tenant(worker * 100 + number), 1, MINUTE);
                    let _ = judge(limits, tenant(worker * 100 + number), 1, MINUTE);
                }
            });
        }
    });
    let counts = limits[0].read();
    assert_eq!(counts.results, [800, 800, 0]);
    assert_eq!(counts.refused, [800, 0, 0]);
}

/// A refusal has a row for each stated amount. The other results have none.
#[test]
fn the_rows_by_amount_are_those_of_the_amounts_a_limit_states() {
    let both = Limit::new([Some(1), Some(10), None], 1.0);
    let of_requests = Limit::new([Some(1), None, None], 1.0);
    let of_tokens = Limit::new([None, Some(10), None], 1.0);
    assert_eq!(
        rows(&both, REFUSED),
        Some(vec![(LimitAmount::Requests, 0), (LimitAmount::Tokens, 0)])
    );
    assert_eq!(
        rows(&of_requests, REFUSED),
        Some(vec![(LimitAmount::Requests, 0)])
    );
    assert_eq!(
        rows(&of_tokens, REFUSED),
        Some(vec![(LimitAmount::Tokens, 0)])
    );
    for place in [0, 2] {
        assert_eq!(rows(&both, place), None, "{}", RESULTS[place]);
    }
    assert_eq!(
        judge(slice::from_ref(&both), NOBODY, 11, MINUTE),
        Some(out_of(LimitAmount::Tokens, 0))
    );
    assert_eq!(
        rows(&both, REFUSED),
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
    let standing = [Limit::new([Some(1), None, None], 1.0)];
    assert_eq!(lacking(&standing, NOBODY, 10, MINUTE), None);
    assert_eq!(
        lacking(&standing, NOBODY, 10, MINUTE),
        Some(LimitAmount::Requests)
    );
    // The limit at its place under the next document states tokens alone.
    let next = Limit::new([None, Some(100), None], 1.0);
    next.succeed(&standing[0]);
    assert_eq!(
        rows(&next, REFUSED),
        Some(vec![(LimitAmount::Requests, 1), (LimitAmount::Tokens, 0)]),
        "the requests' row stays, with its count"
    );
}

/// A refusal names one amount, the first in the order with no room, and
/// its hint is the longest wait of every amount. So a request that finds
/// no request left, and asks more tokens than a whole budget, is refused
/// under the requests with no retry. Once a request is back, it is
/// refused under the tokens.
#[test]
fn a_refusal_no_retry_helps_names_the_first_amount_all_the_same() {
    // One request and a hundred tokens a minute.
    let limits = [Limit::new([Some(1), Some(100), None], 1.0)];
    assert_eq!(lacking(&limits, NOBODY, 10, MINUTE), None);
    assert_eq!(
        judge(&limits, NOBODY, 101, MINUTE),
        Some(out_of(LimitAmount::Requests, 0))
    );
    assert_eq!(
        judge(&limits, NOBODY, 101, 2 * MINUTE),
        Some(out_of(LimitAmount::Tokens, 0)),
        "a minute later the request is back"
    );
}

/// A counter with an output budget names the first amount with no room.
#[test]
fn a_counter_of_three_names_the_first_amount_with_no_room() {
    let budget = Budget::of([Some(2), Some(100), Some(50)], 1.0);
    for (first, amount) in AMOUNTS.into_iter().enumerate() {
        let mut spent = [0.0; EVERY];
        spent[first..].fill(1_000.0);
        let counter = Counter::<EVERY> {
            spent,
            refilled_at: 0,
        };
        assert_ne!(counter.wait(&budget, 10.0), Wait::None);
        assert_eq!(counter.lacks(&budget, 10.0), amount);
    }
    assert_eq!(Counter::<EVERY>::default().wait(&budget, 10.0), Wait::None);
}
