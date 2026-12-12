//! The cases of a limit that states a budget for a kind of token: what a
//! decision charges each kind, what a good end corrects, a budget in debt,
//! the slot such a limit keeps, and the tokens it tells by kind.

use std::{mem::size_of, thread};

use super::*;

/// A token for each microsecond of a minute: a budget that fills one
/// token again in each microsecond, so the cases' refills are whole
/// numbers.
pub(super) const A_MICRO: u32 = 60_000_000;

/// A limit by `by` in `enforce` that states `requests` and `tokens` for a
/// minute, and for the kinds what `kinds` states: the output's tokens,
/// the uncached input's and the cached input's, and no budget of the
/// whole input.
fn by_kind(by: RateLimitBy, plain: (Option<u32>, Option<u32>), kinds: [Option<u32>; 3]) -> Limit {
    let (requests, tokens) = plain;
    let [output, uncached, cached] = kinds;
    let limit = Limit::new(by, requests, tokens, 1.0);
    limit
        .with_kinds([output, uncached, cached, None], 1.0)
        .enforcing(true)
}

/// The word of the request of `tenant` with `tokens` tokens that `limits`
/// pass at `now`, its first decision: the request is charged there.
fn charged(limits: &[Limit], tenant: u64, tokens: u32, now: u64) -> Charged {
    let passed = judge_marking(limits, tenant, tokens, now, |_| ()).expect("the limits have room");
    Charged::first(limits, 0, passed, tenant, tokens)
}

/// The good end, at `now`, of the request that `limits` charged under
/// `word`: it states `tokens_in` tokens of its prompt, `tokens_cached` of
/// them from a cache, and `tokens_out` of its answer. The word of a limit
/// by kind is the list's own, as the engine keeps it.
fn ended(limits: &[Limit], word: Charged, counts: (u32, u32, u32), now: u64) {
    let (tokens_in, tokens_cached, tokens_out) = counts;
    let counts = EndCounts {
        tokens_in,
        tokens_out,
        tokens_cached,
    };
    let by_kind = limits.iter().any(Limit::counts_by_kind);
    true_up(limits, by_kind, word, counts, || now);
}

/// What the one counter of a limit by admission has spent of each amount,
/// in the refusal's order.
fn spent(limit: &Limit) -> [f64; 6] {
    AMOUNTS.map(|amount| limit.spent_of(NOBODY, amount).expect("an amount it keeps"))
}

/// The refusal of a request that `amount` keeps out for `secs` seconds.
const fn out_of(amount: LimitAmount, secs: u16) -> NoRoom {
    NoRoom {
        retry_after_secs: secs,
        amount: Some(amount),
    }
}

/// A decision charges the whole body to the uncached budget, since no
/// cached part is estimated, and nothing to the output's and the cached
/// input's. A body that the uncached budget has no room for is refused
/// under that amount, with the time its refill takes.
#[test]
fn a_decision_charges_the_whole_body_as_uncached_and_no_other_kind() {
    // Thirty tokens of output a minute, a hundred uncached, fifty cached.
    let limits = [by_kind(
        RateLimitBy::Admission,
        (None, None),
        [Some(30), Some(100), Some(50)],
    )];
    let word = charged(&limits, NOBODY, 60, MINUTE);
    assert!(word.any(), "a limit by kind reads its request's end");
    assert_eq!(spent(&limits[0]), [1.0, 60.0, 0.0, 60.0, 0.0, 60.0]);
    // Forty uncached tokens are left: a second body of sixty lacks twenty,
    // which a fifth of a minute fills.
    assert_eq!(
        judge_marking(&limits, NOBODY, 60, MINUTE, |_| ()),
        Err(out_of(LimitAmount::UncachedTokens, 12))
    );
    assert_eq!(
        spent(&limits[0]),
        [1.0, 60.0, 0.0, 60.0, 0.0, 60.0],
        "nothing taken"
    );
    let counts = limits[0].read();
    assert_eq!(counts.results, [1, 1, 0, 0, 0]);
    assert_eq!(counts.refused, [0, 0, 0, 1, 0, 0]);
    assert_eq!(counts.states, [false, false, true, true, true, false]);
    // A body over the whole uncached budget: no retry helps.
    assert_eq!(
        judge_marking(&limits, NOBODY, 101, MINUTE, |_| ()),
        Err(out_of(LimitAmount::UncachedTokens, 0))
    );
}

/// A good end corrects each kind's budget by the counts it states. The
/// uncached budget was charged the whole body, and keeps the prompt's
/// true count less its cached part. The cached budget takes that part,
/// and the output's budget the answer. The tokens of every kind together
/// take the answer and the prompt's true count, less the charge. The
/// limit tells the end's tokens by kind.
#[test]
fn a_good_end_corrects_each_kinds_budget_and_tells_its_tokens() {
    let limits = [by_kind(
        RateLimitBy::Admission,
        (None, Some(1_000)),
        [Some(300), Some(1_000), Some(500)],
    )];
    let word = charged(&limits, NOBODY, 60, MINUTE);
    assert_eq!(spent(&limits[0]), [1.0, 60.0, 0.0, 60.0, 0.0, 60.0]);
    // A prompt of eighty tokens, fifty of them cached, and an answer of
    // twenty.
    ended(&limits, word, (80, 50, 20), MINUTE);
    assert_eq!(spent(&limits[0]), [1.0, 100.0, 20.0, 30.0, 50.0, 80.0]);
    assert_eq!(limits[0].read().told, Some([30, 50, 20]));
    assert_eq!(limits[0].tally(), ([1, 0, 0, 0, 0], 1), "counted once");
}

/// An end may state its output and no prompt: the output's budget takes
/// the answer, and both input budgets keep the decision's charge. A cached
/// count with no prompt's count stands for nothing. An end that states
/// neither count moves nothing, tells nothing, and reads no clock.
#[test]
fn an_end_that_states_its_output_alone_moves_no_input_budget() {
    let limits = [by_kind(
        RateLimitBy::Admission,
        (None, Some(1_000)),
        [Some(300), Some(1_000), Some(500)],
    )];
    let word = charged(&limits, NOBODY, 60, MINUTE);
    ended(&limits, word, (0, 7, 20), MINUTE);
    assert_eq!(spent(&limits[0]), [1.0, 80.0, 20.0, 60.0, 0.0, 60.0]);
    assert_eq!(limits[0].read().told, Some([0, 0, 20]));

    let word = charged(&limits, NOBODY, 60, MINUTE);
    let counts = EndCounts {
        tokens_in: 0,
        tokens_out: 0,
        tokens_cached: 9,
    };
    let no_clock = || -> u64 { panic!("an end that moves nothing reads no clock") };
    true_up(&limits, true, word, counts, no_clock);
    assert_eq!(spent(&limits[0]), [2.0, 140.0, 20.0, 120.0, 0.0, 120.0]);
    assert_eq!(limits[0].read().told, Some([0, 0, 20]));
}

/// A cached count is a part of the prompt: one that an end states over
/// its prompt's count is held to that count. What an end gives back stops
/// at nothing spent: a budget is never more than full.
#[test]
fn a_cached_count_is_held_to_the_prompts_and_a_give_back_stops_at_full() {
    let limits = [by_kind(
        RateLimitBy::Admission,
        (None, None),
        [None, Some(1_000), Some(500)],
    )];
    let word = charged(&limits, NOBODY, 60, MINUTE);
    // Forty tokens of prompt, and ninety said to be cached.
    ended(&limits, word, (40, 90, 0), MINUTE);
    assert_eq!(spent(&limits[0]), [1.0, 40.0, 0.0, 0.0, 40.0, 40.0]);
    assert_eq!(limits[0].read().told, Some([0, 40, 0]));

    // A minute later every budget is full again. An end of a request
    // charged a body of sixty gives the uncached budget its sixty back:
    // nothing is spent of it, and nothing less than nothing.
    let word = charged(&limits, NOBODY, 60, MINUTE);
    ended(&limits, word, (60, 60, 0), 3 * MINUTE);
    let [_, _, _, uncached, cached, _] = spent(&limits[0]);
    assert_eq!((uncached, cached), (0.0, 60.0));
}

/// A budget in debt has no room: an answer takes the output's budget past
/// its amount, and every request is refused under that amount until the
/// refill has paid. The hint counts to then. A budget that holds exactly
/// nothing is not in debt, and a request asks nothing of the output.
#[test]
fn a_budget_in_debt_has_no_room_until_the_refill_has_paid() {
    let limits = [by_kind(
        RateLimitBy::Admission,
        (None, None),
        [Some(A_MICRO), None, None],
    )];
    let word = charged(&limits, NOBODY, 0, MINUTE);
    // An answer of a budget and a half: half a minute of debt.
    ended(&limits, word, (0, 0, A_MICRO / 2 * 3), MINUTE);
    assert_eq!(
        judge_marking(&limits, NOBODY, 0, MINUTE, |_| ()),
        Err(out_of(LimitAmount::OutputTokens, 30))
    );
    assert_eq!(
        judge_marking(&limits, NOBODY, 0, MINUTE + 29 * SECOND, |_| ()),
        Err(out_of(LimitAmount::OutputTokens, 1)),
        "a second of debt is left"
    );
    let paid = MINUTE + 30 * SECOND;
    assert!(judge_marking(&limits, NOBODY, 0, paid, |_| ()).is_ok());
    let [_, _, output, _, _, _] = spent(&limits[0]);
    assert_eq!(output, f64::from(A_MICRO), "nothing is left, and no debt");
    assert_eq!(limits[0].read().refused, [0, 0, 2, 0, 0, 0]);
}

/// The cached budget is charged at a request's end alone, so it refuses
/// as the output's does: in debt, and under its own amount.
#[test]
fn a_cached_budget_in_debt_refuses_under_its_own_amount() {
    let limits = [by_kind(
        RateLimitBy::Admission,
        (None, None),
        [None, None, Some(A_MICRO)],
    )];
    let word = charged(&limits, NOBODY, 10, MINUTE);
    ended(&limits, word, (A_MICRO * 2, A_MICRO * 2, 0), MINUTE);
    assert_eq!(
        judge_marking(&limits, NOBODY, 10, MINUTE, |_| ()),
        Err(out_of(LimitAmount::CachedTokens, 60))
    );
    assert!(judge_marking(&limits, NOBODY, 10, 2 * MINUTE, |_| ()).is_ok());
}

/// One limit by admission in `enforce` that states `tokens` for a minute
/// and what `kinds` states, with buckets of `seconds` of its amounts.
fn of_seconds(tokens: Option<u32>, kinds: [Option<u32>; 4], seconds: u32) -> [Limit; 1] {
    let limit = Limit::new(RateLimitBy::Admission, None, tokens, 1.0);
    [limit
        .with_kinds(kinds, 1.0)
        .bursting(seconds)
        .enforcing(true)]
}

/// Each kind's bucket holds the limit's seconds of burst of its own
/// amount. An answer takes the output's budget past its bucket, and every
/// request is refused under that amount until the refill has paid it down
/// to the bucket. The same answer leaves a bucket of the whole minute
/// with room.
#[test]
fn a_kinds_bucket_holds_its_seconds_and_a_debt_is_paid_down_to_it() {
    // Six seconds of a token a microsecond: a bucket of six million.
    let limits = of_seconds(None, [Some(A_MICRO), None, None, None], 6);
    let word = charged(&limits, NOBODY, 0, MINUTE);
    // An answer of half a minute's amount: twenty-four seconds over the
    // bucket.
    ended(&limits, word, (0, 0, A_MICRO / 2), MINUTE);
    assert_eq!(
        judge_marking(&limits, NOBODY, 0, MINUTE, |_| ()),
        Err(out_of(LimitAmount::OutputTokens, 24))
    );
    assert_eq!(
        judge_marking(&limits, NOBODY, 0, MINUTE + 23 * SECOND, |_| ()),
        Err(out_of(LimitAmount::OutputTokens, 1)),
        "a second over the bucket is left"
    );
    assert!(judge_marking(&limits, NOBODY, 0, MINUTE + 24 * SECOND, |_| ()).is_ok());
    let [_, _, output, _, _, _] = spent(&limits[0]);
    assert_eq!(output, f64::from(A_MICRO / 10), "the bucket's six million");

    let whole = of_seconds(None, [Some(A_MICRO), None, None, None], 60);
    let word = charged(&whole, NOBODY, 0, MINUTE);
    ended(&whole, word, (0, 0, A_MICRO / 2), MINUTE);
    assert!(judge_marking(&whole, NOBODY, 0, MINUTE, |_| ()).is_ok());
}

/// A request that asks more than a minute's amount of one budget is
/// refused under that amount with no retry, under a short bucket too,
/// though each bucket behind it has room. One of the minute's amount
/// passes the full buckets, and the next is kept out by the budget whose
/// bucket it crossed.
#[test]
fn a_request_over_a_minutes_amount_names_its_budget_under_a_short_bucket() {
    // Six thousand tokens a minute and a million uncached, under a second
    // of burst: buckets of a hundred and of a sixtieth of the million.
    let limits = of_seconds(Some(6_000), [None, Some(1_000_000), None, None], 1);
    assert_eq!(
        judge_marking(&limits, NOBODY, 6_001, MINUTE, |_| ()),
        Err(out_of(LimitAmount::Tokens, 0))
    );
    assert_eq!(spent(&limits[0]), [0.0; 6], "nothing taken");
    assert!(judge_marking(&limits, NOBODY, 6_000, MINUTE, |_| ()).is_ok());
    assert_eq!(
        judge_marking(&limits, NOBODY, 10, MINUTE, |_| ()),
        Err(out_of(LimitAmount::Tokens, 60))
    );
    assert_eq!(limits[0].read().refused, [0, 2, 0, 0, 0, 0]);
}

/// A counter of six numbers names the first amount with no room in the
/// refusal's order: the requests, the tokens of every kind together, the
/// output's, the uncached input's, the cached input's, the whole input's.
#[test]
fn a_counter_of_six_names_the_first_amount_with_no_room() {
    let budget = Budget::of(
        [Some(2), Some(100), Some(50), Some(80), Some(40), Some(90)],
        1.0,
    );
    for (first, amount) in AMOUNTS.into_iter().enumerate() {
        // Each amount from `first` on is spent past its budget.
        let mut spent = [0.0; EVERY];
        for over in spent.iter_mut().skip(first) {
            *over = 1_000.0;
        }
        let counter = Counter::<EVERY> {
            spent,
            refilled_at: 0,
        };
        assert_eq!(counter.lacks(&budget, 10.0), amount);
        assert_eq!(counter.kept_out_by(&budget, 10.0), Some(amount));
    }
    let full = Counter::<EVERY>::default();
    assert_eq!(full.kept_out_by(&budget, 10.0), None);
}

/// The look says no wait exactly where the charge finds room, over a
/// counter of six numbers too, and what a request takes behind a look is
/// what a charge takes. The output's and the cached input's numbers are
/// taken nothing of.
#[test]
fn a_counter_of_six_finds_room_exactly_where_its_look_says_no_wait() {
    // At a share of a half: a request and a half, ten tokens, five of
    // output, ten uncached, two and a half cached, ten of input.
    let budget = Budget::of(
        [Some(3), Some(20), Some(10), Some(20), Some(5), Some(20)],
        0.5,
    );
    let (mut with_room, mut without) = (0, 0);
    for halves in 0..=4_u32 {
        for tokens in [0.0, 5.0, 9.75, 10.0, 10.25] {
            for output in [0.0, 4.75, 5.0, 5.25] {
                for (uncached, input) in [(0.0, 0.0), (9.75, 0.0), (10.0, 9.0), (0.0, 10.25)] {
                    for (cached, asked) in [(0.0, 0.0), (2.5, 0.25), (2.75, 1.0), (0.0, 1.0)] {
                        let requests = f64::from(halves) / 2.0;
                        let stood = Counter::<EVERY> {
                            spent: [requests, tokens, output, uncached, cached, input],
                            refilled_at: 0,
                        };
                        let (mut charged, mut taken) = (stood, stood);
                        let room = charged.charge(&budget, asked, 0);
                        let looked = stood.wait(&budget, asked) == Wait::None;
                        assert_eq!(looked, room, "{stood:?} asked {asked}");
                        let kept_out = stood.kept_out_by(&budget, asked);
                        assert_eq!(kept_out.is_none(), room, "{stood:?} asked {asked}");
                        if room {
                            taken.take(asked);
                            assert_eq!(
                                taken.spent.map(f64::to_bits),
                                charged.spent.map(f64::to_bits),
                                "{stood:?} asked {asked}"
                            );
                            let [_, _, of_output, _, of_cached, _] = charged.spent;
                            assert_eq!((of_output, of_cached), (output, cached));
                            with_room += 1;
                        } else {
                            without += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(with_room > 100 && without > 100, "{with_room} {without}");
}

/// A limit that states a kind keeps six numbers a counter, and with its
/// key a slot of sixty-four bytes. A limit that states none keeps the slot
/// of thirty-two bytes and a shard as wide as it was: the three sums that
/// it never writes lie inside the shard's own line.
#[test]
fn a_slot_by_kind_takes_sixty_four_bytes_and_one_with_no_kind_thirty_two() {
    assert_eq!(size_of::<Counter<EVERY>>(), 56);
    assert_eq!(size_of::<(u64, Counter<EVERY>)>(), 64);
    assert_eq!(size_of::<(u64, Counter<PLAIN>)>(), 32);
    assert_eq!(size_of::<Shard<PLAIN>>(), 128);
    assert_eq!(size_of::<Shard<EVERY>>(), 256);
}

/// A limit keeps the slot that its amounts ask for: one that states a
/// kind keeps each amount and tells tokens by kind, and one that states
/// none keeps its two numbers and tells none. A read makes no state.
#[test]
fn a_limit_keeps_the_slot_that_its_amounts_ask_for() {
    let plain = Limit::new(RateLimitBy::Tenant, Some(1), Some(10), 1.0);
    let with_none = Limit::new(RateLimitBy::Tenant, Some(1), None, 1.0).with_kinds([None; 4], 1.0);
    for limit in [&plain, &with_none] {
        assert!(!limit.counts_by_kind());
        assert_eq!(limit.read().told, None);
        assert!(matches!(limit.state().counters, Slot::Plain(_)));
    }
    assert!(plain.counts_tokens() && !with_none.counts_tokens());

    for kinds in [
        [Some(5), None, None, None],
        [None, Some(5), None, None],
        [None, None, Some(5), None],
        [None, None, None, Some(5)],
    ] {
        let limit = Limit::new(RateLimitBy::Tenant, Some(1), None, 1.0).with_kinds(kinds, 1.0);
        assert!(limit.counts_by_kind() && limit.counts_tokens(), "{kinds:?}");
        assert_eq!(limit.read().told, Some([0, 0, 0]), "its rows of zero");
        assert!(limit.state.get().is_none(), "a read makes no state");
        let [output, uncached, cached, input] = kinds.map(|kind| kind.is_some());
        let states = [true, false, output, uncached, cached, input];
        assert_eq!(limit.read().states, states);
        assert!(matches!(limit.state().counters, Slot::ByKind(_)));
    }
}

/// A limit by tenant corrects each tenant's own counter, and tells the
/// tokens of every tenant's ends together. An end is told where it moves
/// no counter too: a tenant whose counter has filled again and was
/// dropped takes no place for an end that only gives back. An end that
/// leaves a debt takes a place first.
#[test]
fn a_limit_by_tenant_corrects_each_tenant_and_tells_every_end() {
    let limits = [by_kind(
        RateLimitBy::Tenant,
        (None, None),
        [Some(300), Some(1_000), Some(500)],
    )];
    let (a, b, c, d) = (tenant(1), tenant(2), tenant(3), tenant(4));
    let of_a = charged(&limits, a, 100, MINUTE);
    let of_b = charged(&limits, b, 200, MINUTE);
    let (of_c, of_d) = (
        charged(&limits, c, 50, MINUTE),
        charged(&limits, d, 0, MINUTE),
    );
    ended(&limits, of_a, (100, 90, 10), MINUTE);
    ended(&limits, of_b, (150, 0, 20), MINUTE);
    let kinds = [
        LimitAmount::OutputTokens,
        LimitAmount::UncachedTokens,
        LimitAmount::CachedTokens,
    ];
    let of = |tenant| kinds.map(|amount| limits[0].spent_of(tenant, amount));
    assert_eq!(of(a), [Some(10.0), Some(10.0), Some(90.0)]);
    assert_eq!(of(b), [Some(20.0), Some(150.0), Some(0.0)]);
    assert_eq!(limits[0].read().told, Some([160, 90, 30]));

    // Two minutes on every counter has filled again, and the pass drops
    // the four.
    limits[0].sweep(3 * MINUTE);
    assert_eq!(limits[0].held(), 0);
    // The end of `c` states the size it was charged and no answer: it
    // moves nothing, takes no place, and is told.
    ended(&limits, of_c, (50, 0, 0), 3 * MINUTE);
    assert_eq!((limits[0].held(), of(c)), (0, [None; 3]));
    assert_eq!(limits[0].read().told, Some([210, 90, 30]));
    // The end of `d` states an answer: a debt to a full budget, which
    // takes a place for its counter.
    ended(&limits, of_d, (0, 0, 40), 3 * MINUTE);
    assert_eq!(limits[0].held(), 1);
    assert_eq!(of(d), [Some(40.0), Some(0.0), Some(0.0)]);
    assert_eq!(limits[0].read().told, Some([210, 90, 70]));
}

/// Under a list with one limit by kind, each limit of a request's word
/// takes what it keeps of the end: the limit with no kind the tokens of
/// every kind together, and the limit by kind each kind's part. An end
/// whose sum moves nothing still moves the two input budgets by its
/// cached part. Under a list with no limit by kind that end is no word.
#[test]
fn a_list_with_a_limit_by_kind_trues_each_limit_up_by_what_it_keeps() {
    let limits = [
        Limit::new(RateLimitBy::Admission, None, Some(1_000), 1.0),
        by_kind(
            RateLimitBy::Admission,
            (None, None),
            [None, Some(1_000), Some(1_000)],
        ),
    ];
    let word = charged(&limits, NOBODY, 100, MINUTE);
    // The prompt's count is the charge, and the end states no answer:
    // eighty of its tokens were cached.
    ended(&limits, word, (100, 80, 0), MINUTE);
    assert_eq!(limits[0].spent(NOBODY), Some(100.0));
    let [_, tokens, _, uncached, cached, _] = spent(&limits[1]);
    assert_eq!((tokens, uncached, cached), (100.0, 20.0, 80.0));
    assert_eq!(limits[0].read().told, None);
    assert_eq!(limits[1].read().told, Some([20, 80, 0]));
    // The limit with no kind writes no tokens by kind under its lock,
    // though the end hands it the kinds: by admission, and by tenant.
    let Slot::Plain(Counters::Admission(lock)) = &limits[0].state().counters else {
        panic!("a limit by admission that states no kind keeps one lock");
    };
    assert_eq!(lock.lock().2, [0; KINDS.len()]);
    let by_tenant = [
        Limit::new(RateLimitBy::Tenant, None, Some(1_000), 1.0),
        by_kind(
            RateLimitBy::Admission,
            (None, None),
            [None, Some(1_000), Some(1_000)],
        ),
    ];
    let word = charged(&by_tenant, 7, 100, MINUTE);
    ended(&by_tenant, word, (100, 80, 0), MINUTE);
    assert_eq!(by_tenant[1].read().told, Some([20, 80, 0]));
    let Slot::Plain(Counters::Tenants(table)) = &by_tenant[0].state().counters else {
        panic!("a limit by tenant that states no kind keeps one table");
    };
    assert_eq!(table.shard(7).0.lock().told, [0; KINDS.len()]);

    let plain = [Limit::new(RateLimitBy::Admission, None, Some(1_000), 1.0)];
    let word = charged(&plain, NOBODY, 100, MINUTE);
    let no_clock = || -> u64 { panic!("an end that moves nothing reads no clock") };
    let counts = EndCounts {
        tokens_in: 100,
        tokens_out: 0,
        tokens_cached: 80,
    };
    true_up(&plain, false, word, counts, no_clock);
    assert_eq!(plain[0].spent(NOBODY), Some(100.0));
}

/// A limit by kind that does not enforce counts the request it would
/// refuse under the kind that had no room, and its rows by amount are
/// those of the amounts it states.
#[test]
fn a_limit_by_kind_that_does_not_enforce_counts_what_it_would_refuse_by_kind() {
    let limit = Limit::new(RateLimitBy::Admission, Some(9), None, 1.0);
    let limit = limit.with_kinds([None, Some(100), None, None], 1.0);
    assert_eq!(limit.charge(NOBODY, 60, MINUTE, |_| ()), Answer::Passed);
    assert_eq!(
        limit.charge(NOBODY, 60, MINUTE, |_| ()),
        Answer::WouldRefuse
    );
    let counts = limit.read();
    assert_eq!(counts.would_refuse, [0, 0, 0, 1, 0, 0]);
    let rows = counts.by_amount(Answer::WouldRefuse as usize);
    assert_eq!(
        rows.map(|rows| rows.collect::<Vec<_>>()),
        Some(vec![
            (LimitAmount::Requests, 0),
            (LimitAmount::UncachedTokens, 1)
        ])
    );
}

/// A limit that states its first kind keeps another slot than the limit
/// that stood at its place: it takes over no counter, and starts full. A
/// limit of the same slot goes on with what was spent, under its own
/// amounts. A limit that states its last kind no more starts full again.
///
/// Its counts go with its counters: a limit of another slot takes none
/// over and counts from zero, and a limit of the same slot goes on with
/// what was counted.
#[test]
fn a_limit_that_changes_its_slot_starts_full_and_one_that_keeps_it_goes_on() {
    let plain = || Limit::new(RateLimitBy::Admission, Some(2), None, 1.0);
    // The requests the limit would refuse, as its series tell them.
    let counted = |limit: &Limit| limit.read().would_refuse[0];
    let standing = plain();
    assert_eq!(standing.passes(5, MINUTE), 2);
    assert_eq!(counted(&standing), 3);
    let first_kind = plain().with_kinds([Some(10), None, None, None], 1.0);
    first_kind.succeed(&standing);
    assert_eq!(counted(&first_kind), 0, "another slot: from zero");
    assert_eq!(first_kind.passes(5, MINUTE), 2, "another slot: full");
    let changed = plain().with_kinds([Some(20), None, None, None], 1.0);
    changed.succeed(&first_kind);
    assert_eq!(counted(&changed), 3, "the same slot: its counts go on");
    assert_eq!(changed.passes(5, MINUTE), 0, "the same slot: it goes on");
    let no_kind = plain();
    no_kind.succeed(&changed);
    assert_eq!(counted(&no_kind), 0, "the first slot again: from zero");
    assert_eq!(no_kind.passes(5, MINUTE), 2, "the first slot again: full");
}

/// A word made again gives nothing back in a shard that has passed a
/// tenant uncounted, for each amount of a limit by kind: what its end
/// takes is taken, and what it would give back is not. The end's tokens
/// are told as ever.
#[test]
fn a_word_made_again_takes_and_gives_nothing_back_where_a_tenant_passed_uncounted() {
    let limits = [by_kind(
        RateLimitBy::Tenant,
        (None, None),
        [Some(300), Some(1_000), Some(500)],
    )];
    let a = tenant(1);
    let first = charged(&limits, a, 100, MINUTE);
    let Slot::ByKind(Counters::Tenants(tenants)) = &limits[0].state().counters else {
        panic!("a limit by tenant that states a kind");
    };
    tenants.shard(a).0.lock().past_bound = 1;
    let retry = Charged::again(&limits, 0, a, 100, true);
    // Forty tokens of prompt, thirty of them cached, and an answer of
    // five: the uncached budget would get ninety back, and gets none.
    ended(&limits, retry, (40, 30, 5), MINUTE);
    let kinds = [
        LimitAmount::OutputTokens,
        LimitAmount::UncachedTokens,
        LimitAmount::CachedTokens,
    ];
    let of = || kinds.map(|amount| limits[0].spent_of(a, amount));
    assert_eq!(of(), [Some(5.0), Some(100.0), Some(30.0)]);
    assert_eq!(limits[0].read().told, Some([10, 30, 5]));
    // The word of the decision that charged settles both ways.
    ended(&limits, first, (40, 30, 5), MINUTE);
    assert_eq!(of(), [Some(10.0), Some(10.0), Some(60.0)]);
}

/// A word that takes alone gives no kind's budget anything back, in a
/// limit by admission too: its end takes each part that the request used
/// beyond its size, and nothing else. The end's tokens are told as ever.
#[test]
fn a_word_that_takes_alone_takes_each_kinds_part_and_gives_none_back() {
    let limits = [by_kind(
        RateLimitBy::Admission,
        (None, Some(1_000)),
        [Some(300), Some(1_000), Some(500)],
    )];
    let _first = charged(&limits, NOBODY, 100, MINUTE);
    assert_eq!(spent(&limits[0]), [1.0, 100.0, 0.0, 100.0, 0.0, 100.0]);
    let retry = Charged::again(&limits, 0, NOBODY, 100, false);
    // Forty tokens of prompt, thirty of them cached, and an answer of
    // five: the tokens of every kind would get fifty-five back, and the
    // uncached budget ninety. Neither gets any. The output's budget and
    // the cached input's take their parts.
    ended(&limits, retry, (40, 30, 5), MINUTE);
    assert_eq!(spent(&limits[0]), [1.0, 100.0, 5.0, 100.0, 30.0, 100.0]);
    assert_eq!(limits[0].read().told, Some([10, 30, 5]));
    // A prompt of a hundred and fifty tokens, none of them cached, and an
    // answer of ten: sixty over the request's size, fifty of them uncached.
    ended(&limits, retry, (150, 0, 10), MINUTE);
    assert_eq!(spent(&limits[0]), [1.0, 160.0, 15.0, 150.0, 30.0, 150.0]);
    assert_eq!(limits[0].read().told, Some([160, 30, 15]));
}

/// The ends of many threads are each told once, over a table of many
/// locks: the tokens by kind sum to what the ends stated.
#[test]
fn the_tokens_told_sum_over_every_lock_at_many_threads() {
    let limits = [by_kind(
        RateLimitBy::Tenant,
        (None, None),
        [Some(u32::MAX), None, None],
    )];
    thread::scope(|scope| {
        for worker in 0..8_u64 {
            let limits = &limits;
            scope.spawn(move || {
                for number in 0..100 {
                    let word = charged(limits, tenant(worker * 100 + number), 10, MINUTE);
                    ended(limits, word, (10, 4, 3), MINUTE);
                }
            });
        }
    });
    assert_eq!(limits[0].read().told, Some([4_800, 3_200, 2_400]));
    assert_eq!(limits[0].tally(), ([800, 0, 0, 0, 0], 800));
}
