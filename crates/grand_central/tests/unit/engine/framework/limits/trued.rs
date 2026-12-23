use std::{cell::Cell, mem::size_of};

use super::*;

impl<const N: usize> Counters<N> {
    fn uncounted_beside(&self, tenant: u64) -> u64 {
        match self {
            Self::Admission(_) => 0,
            Self::Tenants(tenants) => tenants.uncounted_beside(tenant),
        }
    }

    fn spent(&self, tenant: u64) -> Option<[f64; N]> {
        match self {
            Self::Admission(counter) => Some(counter.lock().0.spent),
            Self::Tenants(tenants) => tenants.spent(tenant),
        }
    }
}

impl Limit {
    fn uncounted_beside(&self, tenant: u64) -> u64 {
        match &self.state().counters {
            Slot::Plain(counters) => counters.uncounted_beside(tenant),
            Slot::ByKind(counters) => counters.uncounted_beside(tenant),
        }
    }

    pub(crate) fn spent(&self, tenant: u64) -> Option<f64> {
        self.spent_of(tenant, LimitAmount::Tokens)
    }

    pub(crate) fn spent_of(&self, tenant: u64, amount: LimitAmount) -> Option<f64> {
        let at = amount as usize;
        match &self.state().counters {
            Slot::Plain(counters) => counters.spent(tenant)?.get(at).copied(),
            Slot::ByKind(counters) => counters.spent(tenant)?.get(at).copied(),
        }
    }
}

impl Charged {
    fn limits(&self) -> u8 {
        self.marks & LIMITS
    }

    fn made(&self) -> Again {
        let again = [Again::Sized, Again::Taking, Again::Unsized];
        let made = again.into_iter().find(|again| self.is(*again));
        made.unwrap_or(Again::No)
    }
}

fn true_up(
    limits: &[Limit],
    charged: Charged,
    tokens_in: u32,
    tokens_out: u32,
    now: impl FnOnce() -> u64,
) {
    let counts = EndCounts {
        tokens_in,
        tokens_out,
        tokens_cached: 0,
    };
    let by_kind = limits.iter().any(Limit::counts_by_kind);
    super::super::true_up(limits, by_kind, charged, counts, now);
}

fn a_minute(tokens: u32) -> [Limit; 1] {
    [Limit::new(RateLimitBy::Admission, None, Some(tokens), 1.0).enforcing(true)]
}

const fn out_of_tokens(secs: u16) -> NoRoom {
    NoRoom {
        retry_after_secs: secs,
        amount: Some(LimitAmount::Tokens),
    }
}

fn charged(limits: &[Limit], tenant: u64, tokens: u32, now: u64) -> Charged {
    let passed = judge_marking(limits, tenant, tokens, now, |_| ()).expect("the limits have room");
    Charged::first(limits, 0, passed, tenant, tokens)
}

#[test]
fn a_good_end_takes_the_output_and_the_prompts_true_count_less_the_charge() {
    let limits = a_minute(1_000);
    let word = charged(&limits, NOBODY, 100, MINUTE);
    assert_eq!(
        limits[0].spent(NOBODY),
        Some(100.0),
        "the size the request stated"
    );
    true_up(&limits, word, 120, 30, || MINUTE);
    assert_eq!(limits[0].spent(NOBODY), Some(150.0));
    assert_eq!(
        limits[0].tally(),
        ([1, 0, 0, 0, 0], 1),
        "one request passed, and the end counted nothing"
    );
}

#[test]
fn a_give_back_stops_at_a_full_budget() {
    let limits = a_minute(1_000);
    let word = charged(&limits, NOBODY, 100, MINUTE);
    true_up(&limits, word, 40, 10, || MINUTE);
    assert_eq!(limits[0].spent(NOBODY), Some(50.0));
    // A refill can restore the full budget before the refund arrives.
    let word = charged(&limits, NOBODY, 100, 3 * MINUTE);
    true_up(&limits, word, 40, 10, || 13 * MINUTE);
    assert_eq!(limits[0].spent(NOBODY), Some(0.0));
    assert_eq!(
        judge_marking(&limits, NOBODY, 1_000, 13 * MINUTE, |_| ()),
        Ok(1),
        "the whole budget"
    );
    assert_eq!(
        judge_marking(&limits, NOBODY, 1, 13 * MINUTE, |_| ()),
        Err(out_of_tokens(1)),
        "and not a token more"
    );
}

#[test]
fn a_long_answer_leaves_a_debt_that_the_refill_pays() {
    let limits = a_minute(100);
    let word = charged(&limits, NOBODY, 80, MINUTE);
    true_up(&limits, word, 80, 120, || MINUTE);
    assert_eq!(limits[0].spent(NOBODY), Some(200.0));
    assert_eq!(
        judge_marking(&limits, NOBODY, 1, MINUTE, |_| ()),
        Err(out_of_tokens(61))
    );
    assert_eq!(
        judge_marking(&limits, NOBODY, 1, 2 * MINUTE, |_| ()),
        Err(out_of_tokens(1))
    );
    assert_eq!(
        judge_marking(&limits, NOBODY, 100, 12 * MINUTE, |_| ()),
        Ok(1),
        "the budget is whole again"
    );
}

#[test]
fn a_good_end_under_the_charge_shortens_the_wait_behind_a_shares_debt() {
    let limit = Limit::new(RateLimitBy::Admission, None, Some(60_000), 0.125);
    let limits = [limit.enforcing(true)];
    let word = charged(&limits, NOBODY, 8_000, MINUTE);
    assert_eq!(limits[0].spent(NOBODY), Some(8_000.0), "charged whole");
    assert_eq!(
        judge_marking(&limits, NOBODY, 500, MINUTE, |_| ()),
        Err(out_of_tokens(8))
    );
    true_up(&limits, word, 7_000, 400, || MINUTE);
    assert_eq!(limits[0].spent(NOBODY), Some(7_400.0));
    assert_eq!(
        judge_marking(&limits, NOBODY, 500, MINUTE, |_| ()),
        Err(out_of_tokens(4))
    );
}

#[test]
fn an_end_settles_by_the_counts_it_states() {
    let limits = a_minute(1_000);
    let word = charged(&limits, NOBODY, 100, MINUTE);
    true_up(&limits, word, 0, 0, || MINUTE);
    assert_eq!(limits[0].spent(NOBODY), Some(100.0), "no count stated");
    true_up(&limits, word, 0, 30, || MINUTE);
    assert_eq!(
        limits[0].spent(NOBODY),
        Some(130.0),
        "the output alone: the charge of the prompt stands"
    );
    let limits = a_minute(1_000);
    let unsized_word = charged(&limits, NOBODY, 0, MINUTE);
    assert_eq!(limits[0].spent(NOBODY), Some(0.0), "no size, no token");
    true_up(&limits, unsized_word, 120, 30, || MINUTE);
    assert_eq!(
        limits[0].spent(NOBODY),
        Some(150.0),
        "the prompt's count and the output"
    );
}

#[test]
fn a_retry_that_states_no_size_settles_its_output_alone() {
    let limits = a_minute(1_000);
    let failed = charged(&limits, NOBODY, 100, MINUTE);
    assert!(failed.any() && failed.made() == Again::No);
    let retry = Charged::again(&limits, 0, NOBODY, 0, false);
    assert!(retry.any() && retry.made() == Again::Unsized);
    true_up(&limits, retry, 120, 30, || MINUTE);
    assert_eq!(
        limits[0].spent(NOBODY),
        Some(130.0),
        "that size and the output"
    );

    let limits = a_minute(1_000);
    let _failed = charged(&limits, NOBODY, 0, MINUTE);
    let retry = Charged::again(&limits, 0, NOBODY, 0, false);
    true_up(&limits, retry, 120, 30, || MINUTE);
    assert_eq!(limits[0].spent(NOBODY), Some(30.0), "the output alone");

    let limits = a_minute(1_000);
    let _failed = charged(&limits, NOBODY, 100, MINUTE);
    let retry = Charged::again(&limits, 0, NOBODY, 100, false);
    assert_eq!(retry.made(), Again::Taking);
    true_up(&limits, retry, 120, 30, || MINUTE);
    assert_eq!(limits[0].spent(NOBODY), Some(150.0));
}

#[test]
fn a_word_that_takes_alone_gives_nothing_back() {
    let by_tenant = [Limit::new(RateLimitBy::Tenant, None, Some(1_000), 1.0).enforcing(true)];
    for (limits, who) in [(a_minute(1_000), NOBODY), (by_tenant, tenant(1))] {
        let _other = charged(&limits, who, 100, MINUTE);
        let takes = Charged::again(&limits, 0, who, 100, false);
        assert_eq!(takes.made(), Again::Taking);
        true_up(&limits, takes, 40, 10, || panic!("no counter moves"));
        assert_eq!(limits[0].spent(who), Some(100.0), "nothing comes back");
        true_up(&limits, takes, 120, 30, || MINUTE);
        assert_eq!(limits[0].spent(who), Some(150.0), "the rest is taken");
        let gives = Charged::again(&limits, 0, who, 100, true);
        assert_eq!(gives.made(), Again::Sized);
        true_up(&limits, gives, 40, 10, || MINUTE);
        assert_eq!(limits[0].spent(who), Some(100.0), "this one gives back");
    }
}

#[test]
fn a_word_names_the_limits_of_tokens_that_charged_its_request() {
    let limits = [
        Limit::new(RateLimitBy::Admission, Some(10), None, 1.0).enforcing(true),
        Limit::new(RateLimitBy::Tenant, None, Some(5), 1.0),
        Limit::new(RateLimitBy::Admission, None, Some(1_000), 1.0).enforcing(true),
        Limit::new(RateLimitBy::Tenant, None, Some(1_000), 1.0),
    ];
    let a = tenant(1);
    let passed =
        judge_marking(&limits, a, 100, MINUTE, |_| ()).expect("no limit that enforces refuses");
    assert_eq!(passed, 0b1101, "the second had no room and took nothing");
    let word = Charged::first(&limits, 0, passed, a, 100);
    assert_eq!(
        word.limits(),
        0b1100,
        "a limit of requests is never trued up"
    );
    true_up(&limits, word, 100, 50, || MINUTE);
    assert_eq!(limits[2].spent(a), Some(150.0));
    assert_eq!(limits[3].spent(a), Some(150.0));
    assert_eq!(
        limits[1].spent(a),
        Some(0.0),
        "the limit that took nothing is not moved"
    );
    let again = Charged::again(&limits, 0, a, 100, true);
    assert_eq!(again.limits(), 0b1110, "every limit of tokens");

    let passed = judge_marking(&limits, NOBODY, 100, MINUTE, |_| ())
        .expect("no limit that enforces refuses");
    assert_eq!(passed, 0b0101);
    let word = Charged::first(&limits, 0, passed, NOBODY, 100);
    assert_eq!(word.limits(), 0b0100);
    let again = Charged::again(&limits, 0, NOBODY, 100, false);
    assert_eq!(again.limits(), 0b0100, "no limit by tenant reads it");

    let counted = [Limit::new(RateLimitBy::Admission, Some(10), None, 1.0)];
    let passed = judge_marking(&counted, a, 100, MINUTE, |_| ()).expect("counted alone");
    assert_eq!(passed, 0b1);
    assert_eq!(Charged::first(&counted, 0, passed, a, 100), Charged::NONE);
    assert_eq!(Charged::again(&counted, 0, a, 100, true), Charged::NONE);
    assert_eq!(Charged::again(&counted, 0, a, 100, false), Charged::NONE);
}

#[test]
fn a_tenant_that_passed_uncounted_past_the_bound_takes_the_word_of_no_limit() {
    let limits = [Limit::new(RateLimitBy::Tenant, None, Some(1_000), 1.0).enforcing(true)];
    let tenants = u64::try_from(TENANTS).expect("a count that fits");
    for number in 0..tenants {
        assert_eq!(
            judge_marking(&limits, tenant(number), 1, MINUTE, |_| ()),
            Ok(1)
        );
    }
    let new = tenant(tenants);
    let passed = judge_marking(&limits, new, 100, MINUTE, |_| ()).expect("it passes uncounted");
    assert_eq!(passed, 0, "the limit took nothing of it");
    assert!(!Charged::first(&limits, 0, passed, new, 100).any());
}

fn overflowed() -> ([Limit; 1], u64) {
    let limits = [Limit::new(RateLimitBy::Tenant, None, Some(60), 1.0).enforcing(true)];
    let tenants = u64::try_from(TENANTS).expect("a count that fits");
    for number in 0..tenants {
        assert_eq!(
            judge_marking(&limits, tenant(number), 1, MINUTE, |_| ()),
            Ok(1)
        );
    }
    let late = tenant(tenants);
    let passed = judge_marking(&limits, late, 40, MINUTE, |_| ()).expect("it passes uncounted");
    assert!(!Charged::first(&limits, 0, passed, late, 40).any());
    limits[0].sweep(3 * MINUTE);
    assert_eq!(limits[0].held(), 0, "every counter has filled again");
    (limits, late)
}

#[test]
fn a_word_made_again_gives_back_nothing_of_another_requests_charge() {
    let (limits, late) = overflowed();
    let other = charged(&limits, late, 40, 3 * MINUTE);
    assert_eq!(limits[0].spent(late), Some(40.0));
    let retry = Charged::again(&limits, 0, late, 40, true);
    assert!(retry.any(), "the word made again names the tenant's limit");
    assert_eq!(retry.made(), Again::Sized, "a word that gives back");
    true_up(&limits, retry, 10, 5, || 3 * MINUTE);
    assert_eq!(
        limits[0].spent(late),
        Some(40.0),
        "the other request's forty stand"
    );
    true_up(&limits, retry, 50, 10, || 3 * MINUTE);
    assert_eq!(limits[0].spent(late), Some(60.0), "a debt is taken");
    true_up(&limits, other, 10, 5, || 3 * MINUTE);
    assert_eq!(
        limits[0].spent(late),
        Some(35.0),
        "it is given its own back"
    );
}

#[test]
fn a_shard_that_counted_every_tenant_gives_back_to_a_word_made_again() {
    let (limits, late) = overflowed();
    assert_eq!(limits[0].uncounted_beside(late), 1);
    let counted = |other: &u64| limits[0].uncounted_beside(*other) == 0;
    let elsewhere = (0..).map(tenant).find(counted);
    let elsewhere = elsewhere.expect("the tenants fall in every shard");
    let _first = charged(&limits, elsewhere, 40, 3 * MINUTE);
    let turn = Charged::again(&limits, 0, elsewhere, 40, true);
    true_up(&limits, turn, 10, 5, || 3 * MINUTE);
    assert_eq!(limits[0].spent(elsewhere), Some(15.0));
}

#[test]
fn a_word_made_again_settles_both_ways_where_nobody_passed_uncounted() {
    let by_tenant = [Limit::new(RateLimitBy::Tenant, None, Some(1_000), 1.0).enforcing(true)];
    for (limits, who) in [(a_minute(1_000), NOBODY), (by_tenant, tenant(1))] {
        let _failed = charged(&limits, who, 100, MINUTE);
        let retry = Charged::again(&limits, 0, who, 100, true);
        true_up(&limits, retry, 40, 10, || MINUTE);
        assert_eq!(limits[0].spent(who), Some(50.0), "the rest is given back");
        true_up(&limits, retry, 120, 30, || MINUTE);
        assert_eq!(limits[0].spent(who), Some(100.0), "the rest is taken");
    }
}

#[test]
fn an_end_that_moves_no_counter_reads_no_clock() {
    let limits = a_minute(1_000);
    let word = charged(&limits, NOBODY, 100, MINUTE);
    let reads = Cell::new(0);
    let clock = || {
        reads.set(reads.get() + 1);
        MINUTE
    };
    true_up(&limits, word, 0, 0, clock);
    true_up(&limits, word, 70, 30, clock);
    assert_eq!(reads.get(), 0, "neither end moves a counter");
    true_up(&limits, word, 0, 30, clock);
    assert_eq!(
        reads.get(),
        1,
        "the end that moves one reads the clock once"
    );
}

#[test]
fn a_late_end_gives_nothing_to_a_dropped_counter_and_a_debt_takes_one() {
    let limits = [Limit::new(RateLimitBy::Tenant, None, Some(1_000), 1.0)];
    let a = tenant(1);
    let word = charged(&limits, a, 100, MINUTE);
    limits[0].sweep(11 * MINUTE);
    assert_eq!(limits[0].held(), 0, "the counter has filled again");
    true_up(&limits, word, 40, 10, || 11 * MINUTE);
    assert_eq!((limits[0].held(), limits[0].spent(a)), (0, None));
    true_up(&limits, word, 100, 250, || 11 * MINUTE);
    assert_eq!((limits[0].held(), limits[0].spent(a)), (1, Some(250.0)));
    limits[0].sweep(11 * MINUTE + 10 * SECOND);
    assert_eq!(limits[0].held(), 1, "a tenant in debt keeps its counter");
    limits[0].sweep(12 * MINUTE);
    assert_eq!(limits[0].held(), 0);
}

#[test]
fn a_word_takes_sixteen_bytes() {
    assert_eq!(size_of::<Charged>(), 16);
    assert_eq!(Charged::default(), Charged::NONE);
    assert!(!Charged::NONE.any());
}

/// The gateway tracks tokens left and Grand Central tracks spend. Both allow debt and cap the
/// balance at capacity after refill. The first example uses the gateway limiter's own numbers.
#[test]
fn a_counter_settles_by_the_gateway_limiters_rule() {
    let budget = Budget::of([None, Some(600), None, None, None, None], 1.0);
    let tokens = budget.0[1].whole.get();
    let left = |counter: &Counter<PLAIN>| tokens - counter.spent[1];
    let mut counter = Counter::default();
    assert!(counter.charge(&budget, 100.0, 0));
    assert_eq!(left(&counter), 500.0);
    counter.true_up(&budget, 50.0, 0);
    assert_eq!(left(&counter), 450.0);
    counter.true_up(&budget, -1_000.0, 0);
    assert_eq!(left(&counter), 600.0, "a refund stops at the capacity");

    for spent in [0.0, 50.0, 100.0, 600.0, 700.0] {
        for delta in [-1_000.0, -50.0, 0.0, 50.0, 1_000.0] {
            let mut counter = Counter::<PLAIN> {
                spent: [0.0, spent],
                refilled_at: 0,
            };
            counter.true_up(&budget, delta, 0);
            let available = tokens - spent;
            let settled = (available - delta).min(tokens);
            assert_eq!(left(&counter), settled, "spent {spent}, delta {delta}");
        }
    }
}

#[test]
fn a_carried_over_limit_tracks_continuity_and_settles_per_limit() {
    let gen1 = [Limit::new(RateLimitBy::Admission, None, Some(1_000), 1.0).enforcing(true)];
    gen1[0].held_under(1);
    let first = charged(&gen1, NOBODY, 100, MINUTE);

    let gen2 = [
        Limit::new(RateLimitBy::Admission, None, Some(2_000), 1.0).enforcing(true),
        Limit::new(RateLimitBy::Admission, None, Some(1_000), 1.0).enforcing(true),
    ];
    for limit in &gen2 {
        limit.held_under(2);
    }
    gen2[0].succeed(&gen1[0]);
    let _other = charged(&gen2, NOBODY, 100, MINUTE);
    assert_eq!(gen2[0].carried_since()[0], 1);
    assert_eq!(gen2[1].carried_since()[0], 2);

    let word = Charged::turned(&gen2, 0, 1, first, NOBODY, 100);
    assert_eq!(word.made(), Again::Sized);
    true_up(&gen2, word, 30, 10, || MINUTE);
    assert_eq!(gen2[0].spent(NOBODY), Some(140.0));
    assert_eq!(gen2[1].spent(NOBODY), Some(100.0));
    true_up(&gen2, word, 120, 30, || MINUTE);
    assert_eq!(gen2[0].spent(NOBODY), Some(190.0));
    assert_eq!(gen2[1].spent(NOBODY), Some(150.0));

    let dropped = Limit::new(RateLimitBy::Admission, Some(60), None, 1.0).enforcing(true);
    dropped.held_under(3);
    dropped.succeed(&gen2[0]);
    assert_eq!(dropped.carried_since()[0], u64::MAX);
    let added_back = Limit::new(RateLimitBy::Admission, None, Some(1_000), 1.0).enforcing(true);
    added_back.held_under(4);
    added_back.succeed(&dropped);
    assert_eq!(added_back.carried_since()[0], 4);
    assert_eq!(
        Charged::turned(&[added_back], 0, 1, first, NOBODY, 100).made(),
        Again::Taking
    );
}

#[test]
fn adding_a_token_budget_tracks_continuity_per_amount_and_requires_shared_state() {
    let gen1 = [Limit::new(RateLimitBy::Admission, None, None, 1.0)
        .with_kinds([None, Some(1_000), Some(1_000), None], 1.0)
        .enforcing(true)];
    gen1[0].held_under(1);
    let charge_est = |limits: &[Limit]| {
        let held = Held::of(100, 80);
        let passed =
            judge_estimated(limits, NOBODY, held, MINUTE, |_| ()).expect("limits have room");
        Charged::first(limits, 0, passed, NOBODY, 100).holding(held.cached())
    };
    let first1 = charge_est(&gen1);
    let first2 = charge_est(&gen1);
    gen1[0].settle(MINUTE + 1);

    let gen2 = [Limit::new(RateLimitBy::Admission, None, None, 1.0)
        .with_kinds([None, Some(1_000), Some(1_000), Some(1_000)], 1.0)
        .enforcing(true)];
    gen2[0].held_under(2);
    gen2[0].succeed(&gen1[0]);
    let _other = charged(&gen2, NOBODY, 500, MINUTE + 1);

    let word1 = Charged::turned(&gen2, 0, 1, first1, NOBODY, 100).holding(80);
    super::super::true_up(
        &gen2,
        true,
        word1,
        EndCounts {
            tokens_in: 100,
            tokens_out: 0,
            tokens_cached: 0,
        },
        || MINUTE + 1,
    );
    let spent = |amount| gen2[0].spent_of(NOBODY, amount).expect("kind counter");
    assert!(
        (619.0..=621.0).contains(&spent(LimitAmount::UncachedTokens)),
        "uncached should debit +80 from 540, got {}",
        spent(LimitAmount::UncachedTokens)
    );
    assert!(
        (79.0..=81.0).contains(&spent(LimitAmount::CachedTokens)),
        "cached should refund -80 from 160, got {}",
        spent(LimitAmount::CachedTokens)
    );
    assert!(
        (499.0..=501.0).contains(&spent(LimitAmount::InputTokens)),
        "input should stay at 500, got {}",
        spent(LimitAmount::InputTokens)
    );

    let word2 = Charged::turned(&gen2, 0, 1, first2, NOBODY, 100).holding(80);
    super::super::true_up(
        &gen2,
        true,
        word2,
        EndCounts {
            tokens_in: 50,
            tokens_out: 0,
            tokens_cached: 0,
        },
        || MINUTE + 1,
    );
    assert!(
        (649.0..=651.0).contains(&spent(LimitAmount::UncachedTokens)),
        "uncached should debit +30 from 620, got {}",
        spent(LimitAmount::UncachedTokens)
    );
    assert!(
        spent(LimitAmount::CachedTokens) <= 1.0,
        "cached should refund -80 to ~0, got {}",
        spent(LimitAmount::CachedTokens)
    );
    assert!(
        (499.0..=501.0).contains(&spent(LimitAmount::InputTokens)),
        "newly added input budget must not refund -50, got {}",
        spent(LimitAmount::InputTokens)
    );

    let plain1 = a_minute(1_000);
    plain1[0].held_under(1);
    let plain_first = charged(&plain1, NOBODY, 100, MINUTE);
    let unshared = a_minute(1_000);
    unshared[0].held_under(2);
    let _own = charged(&unshared, NOBODY, 100, MINUTE);
    unshared[0].succeed(&plain1[0]);
    let turn = Charged::turned(&unshared, 0, 1, plain_first, NOBODY, 100);
    true_up(&unshared, turn, 20, 0, || MINUTE);
    assert_eq!(
        unshared[0].spent(NOBODY),
        Some(100.0),
        "unshared state must not inherit carried_since or refund"
    );
}
