//! Only marked token limits settle a successful end. `Charged::first` marks those that charged
//! the request. `Charged::again` marks all applicable token limits without charging again.

use std::{cell::Cell, mem::size_of};

use super::*;

impl<const N: usize> Counters<N> {
    /// Uncounted passes past the bound in this tenant's shard. Zero for admission limits.
    fn uncounted_beside(&self, tenant: u64) -> u64 {
        match self {
            Self::Admission(_) => 0,
            Self::Tenants(tenants) => tenants.shard(tenant).0.lock().past_bound,
        }
    }

    fn spent(&self, tenant: u64) -> Option<[f64; N]> {
        match self {
            Self::Admission(counter) => Some(counter.lock().0.spent),
            Self::Tenants(tenants) => {
                let shard = tenants.shard(tenant).0.lock();
                shard.counters.get(&tenant).map(|counter| counter.spent)
            }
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

    /// Total tokens spent, with the same counter selection as `Self::spent_of`.
    pub(crate) fn spent(&self, tenant: u64) -> Option<f64> {
        self.spent_of(tenant, LimitAmount::Tokens)
    }

    /// Read without refilling. An admission limit has one counter. Return `None` for an absent
    /// tenant counter or an amount the counter does not keep.
    pub(crate) fn spent_of(&self, tenant: u64, amount: LimitAmount) -> Option<f64> {
        let at = amount as usize;
        match &self.state().counters {
            Slot::Plain(counters) => counters.spent(tenant)?.get(at).copied(),
            Slot::ByKind(counters) => counters.spent(tenant)?.get(at).copied(),
        }
    }
}

impl Charged {
    /// One bit per limit, in admission list order.
    fn limits(&self) -> u8 {
        self.marks & LIMITS
    }

    /// `Again::No` has no bit of its own.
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

/// Settlement adjusts spend without counting the request a second time.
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

/// The next request waits for the debt plus its own tokens.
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

/// On a first attempt, a reported prompt replaces the size estimate, even if no size was given.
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

/// An unsized retry leaves any original prompt charge intact, even if the end reports a prompt.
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

/// A retry or a ticket under a new spec may see limits that never charged the request.
/// `Again::Taking` therefore takes only the excess and cannot refund another request's tokens.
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

/// Without a tenant, neither the original nor the rebuilt charge marks a tenant limit.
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

/// With no token limit marked, no limit reads the end.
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

/// The returned tenant passed uncounted before the sweep freed all counters.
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

/// Even under the issuing spec, a rebuilt ticket charge cannot refund in a shard that passed
/// a tenant uncounted. The counter may belong to a later request. Excess usage still counts.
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

/// `Again::Sized` allows refunds for admission limits and in shards with no uncounted passes.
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

/// For plain limits, skip the clock on zero change or a suppressed `Again::Taking` refund.
/// Otherwise, read it once for all marked limits.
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

/// A dropped counter means a full budget. Only a positive adjustment needs a new slot.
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
