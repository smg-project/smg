//! The cases of the true-up: what a limit of tokens takes at a lease's
//! good end, and the word that is kept of a request's charge until then.

use std::{cell::Cell, mem::size_of};

use super::*;

impl<const N: usize> Counters<N> {
    /// How many tenants the shard of `tenant` has passed uncounted past
    /// the table's bound: none for the one counter of a limit by
    /// admission.
    fn uncounted_beside(&self, tenant: u64) -> u64 {
        match self {
            Self::Admission(_) => 0,
            Self::Tenants(tenants) => tenants.shard(tenant).0.lock().past_bound,
        }
    }

    /// What the counter of `tenant` has spent of each amount it keeps, as
    /// it stands, read with no refill.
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
    /// How many tenants the shard of `tenant` has passed uncounted past
    /// the table's bound: none under a limit by admission, which holds one
    /// counter.
    fn uncounted_beside(&self, tenant: u64) -> u64 {
        match &self.state().counters {
            Slot::Plain(counters) => counters.uncounted_beside(tenant),
            Slot::ByKind(counters) => counters.uncounted_beside(tenant),
        }
    }

    /// The tokens that the counter of `tenant` has spent as it stands,
    /// read with no refill: the one counter of a limit by admission, and
    /// `None` for a tenant the table does not hold. The cases of an end
    /// that reaches a limit through the engine read it too.
    pub(crate) fn spent(&self, tenant: u64) -> Option<f64> {
        self.spent_of(tenant, LimitAmount::Tokens)
    }

    /// What the counter of `tenant` has spent of `amount` as it stands
    /// ([`Self::spent`]): `None` for an amount that the limit's counters
    /// do not keep too.
    pub(crate) fn spent_of(&self, tenant: u64, amount: LimitAmount) -> Option<f64> {
        let at = amount as usize;
        match &self.state().counters {
            Slot::Plain(counters) => counters.spent(tenant)?.get(at).copied(),
            Slot::ByKind(counters) => counters.spent(tenant)?.get(at).copied(),
        }
    }
}

impl Charged {
    /// The limits that the word names, a bit a limit by its place in its
    /// admission's list.
    fn limits(&self) -> u8 {
        self.marks & LIMITS
    }

    /// How the word was made: again, and with what size, or by the
    /// decision that charged its request.
    fn made(&self) -> Again {
        let again = [Again::Sized, Again::Taking, Again::Unsized];
        let made = again.into_iter().find(|again| self.is(*again));
        made.unwrap_or(Again::No)
    }
}

/// The true-up of the end of a request that `limits` charged, where the
/// end states `tokens_in` and `tokens_out` and no cached part: the word
/// of a limit by kind is the list's own.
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

/// One limit by admission of `tokens` tokens a minute, which enforces.
fn a_minute(tokens: u32) -> [Limit; 1] {
    [Limit::new(RateLimitBy::Admission, None, Some(tokens), 1.0).enforcing(true)]
}

/// The refusal of a request that a budget of tokens keeps out for `secs`
/// seconds.
const fn out_of_tokens(secs: u16) -> NoRoom {
    NoRoom {
        retry_after_secs: secs,
        amount: Some(LimitAmount::Tokens),
    }
}

/// The word of the request of `tenant` with `tokens` tokens that `limits`
/// pass at `now`, its first decision: the request is charged there.
fn charged(limits: &[Limit], tenant: u64, tokens: u32, now: u64) -> Charged {
    let passed = judge_marking(limits, tenant, tokens, now, |_| ()).expect("the limits have room");
    Charged::first(limits, 0, passed, tenant, tokens)
}

/// At a good end a limit takes the output's tokens and the prompt's true
/// count, less the charge. The true-up moves the counter and no count of
/// the limit's answers: a request is counted once.
#[test]
fn a_good_end_takes_the_output_and_the_prompts_true_count_less_the_charge() {
    let limits = a_minute(1_000);
    let word = charged(&limits, NOBODY, 100, MINUTE);
    assert_eq!(
        limits[0].spent(NOBODY),
        Some(100.0),
        "the size the request stated"
    );
    // The prompt held 120 tokens and the answer 30: fifty beyond the charge.
    true_up(&limits, word, 120, 30, || MINUTE);
    assert_eq!(limits[0].spent(NOBODY), Some(150.0));
    assert_eq!(
        limits[0].tally(),
        ([1, 0, 0, 0, 0], 1),
        "one request passed, and the end counted nothing"
    );
}

/// A request that took less than its charge is given the rest back, and a
/// budget is never more than full: a give-back to a counter that has
/// filled again leaves nothing spent, and the next request finds the
/// whole amount and no more.
#[test]
fn a_give_back_stops_at_a_full_budget() {
    let limits = a_minute(1_000);
    let word = charged(&limits, NOBODY, 100, MINUTE);
    // A prompt of 40 tokens and an answer of 10: fifty under the charge.
    true_up(&limits, word, 40, 10, || MINUTE);
    assert_eq!(limits[0].spent(NOBODY), Some(50.0));
    // The same end ten minutes behind its charge: the counter has filled
    // again, and the fifty are not given twice.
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

/// An answer longer than the budget has room for leaves the counter in
/// debt, and the refill pays the debt: the next request waits for what the
/// debt and its own part lack together.
#[test]
fn a_long_answer_leaves_a_debt_that_the_refill_pays() {
    // A hundred tokens a minute.
    let limits = a_minute(100);
    let word = charged(&limits, NOBODY, 80, MINUTE);
    // The answer ran to 120 tokens: a hundred over the whole amount.
    true_up(&limits, word, 80, 120, || MINUTE);
    assert_eq!(limits[0].spent(NOBODY), Some(200.0));
    // One token lacks a hundred and one: 60.6 seconds of refill.
    assert_eq!(
        judge_marking(&limits, NOBODY, 1, MINUTE, |_| ()),
        Err(out_of_tokens(61))
    );
    // A minute pays the debt and gives nothing back beyond it.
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

/// A request over its host's share is charged whole from a full counter,
/// and the counter owes what crosses the bucket. A good end that states
/// less than the charge gives the rest back, so the request behind the
/// debt waits the shorter time.
#[test]
fn a_good_end_under_the_charge_shortens_the_wait_behind_a_shares_debt() {
    // An eighth of sixty thousand tokens a minute: 7,500 for this host.
    let limit = Limit::new(RateLimitBy::Admission, None, Some(60_000), 0.125);
    let limits = [limit.enforcing(true)];
    let word = charged(&limits, NOBODY, 8_000, MINUTE);
    assert_eq!(limits[0].spent(NOBODY), Some(8_000.0), "charged whole");
    // Five hundred behind it lack a thousand: eight seconds of refill.
    assert_eq!(
        judge_marking(&limits, NOBODY, 500, MINUTE, |_| ()),
        Err(out_of_tokens(8))
    );
    // The prompt held 7,000 tokens and the answer 400: 600 under the charge.
    true_up(&limits, word, 7_000, 400, || MINUTE);
    assert_eq!(limits[0].spent(NOBODY), Some(7_400.0));
    // The same request lacks four hundred now: 3.2 seconds of refill.
    assert_eq!(
        judge_marking(&limits, NOBODY, 500, MINUTE, |_| ()),
        Err(out_of_tokens(4))
    );
}

/// An end that states no count of its prompt takes the output, and the
/// prompt's charge stands. One that states neither count moves nothing. A
/// request that stated no size at its decision is charged its prompt's
/// true count at its end.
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

/// A retry charges nothing and takes the word made again. One that states
/// no size takes a word with no prompt part, and its good end settles its
/// output alone. So a request whose first attempt stated its size ends at
/// that size and the output, and one that stated none at both attempts
/// ends at the output alone. A retry that states its size again takes what
/// it used beyond that size, as its first attempt would have.
#[test]
fn a_retry_that_states_no_size_settles_its_output_alone() {
    // The first attempt stated a hundred tokens and failed: its charge
    // stands. The retry states none.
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

    // No attempt stated a size.
    let limits = a_minute(1_000);
    let _failed = charged(&limits, NOBODY, 0, MINUTE);
    let retry = Charged::again(&limits, 0, NOBODY, 0, false);
    true_up(&limits, retry, 120, 30, || MINUTE);
    assert_eq!(limits[0].spent(NOBODY), Some(30.0), "the output alone");

    // The retry states the first attempt's size again.
    let limits = a_minute(1_000);
    let _failed = charged(&limits, NOBODY, 100, MINUTE);
    let retry = Charged::again(&limits, 0, NOBODY, 100, false);
    assert_eq!(retry.made(), Again::Taking);
    true_up(&limits, retry, 120, 30, || MINUTE);
    assert_eq!(limits[0].spent(NOBODY), Some(150.0));
}

/// A word that takes alone gives nothing back, in any counter: the word
/// of a retry, which states nothing of its first attempt, and of a
/// ticket's turn behind a pushed document. A limit may have begun to count
/// tokens since that first decision, and then it never charged the
/// request. So an end under the size leaves the counter where another
/// request put it, and reads no clock. An end beyond the size is taken.
/// The same word that gives back settles both ways.
#[test]
fn a_word_that_takes_alone_gives_nothing_back() {
    let by_tenant = [Limit::new(RateLimitBy::Tenant, None, Some(1_000), 1.0).enforcing(true)];
    for (limits, who) in [(a_minute(1_000), NOBODY), (by_tenant, tenant(1))] {
        // Another request's hundred tokens: this limit never charged the
        // request of the word.
        let _other = charged(&limits, who, 100, MINUTE);
        let takes = Charged::again(&limits, 0, who, 100, false);
        assert_eq!(takes.made(), Again::Taking);
        // A prompt of forty tokens and an answer of ten: fifty under the size.
        true_up(&limits, takes, 40, 10, || panic!("no counter moves"));
        assert_eq!(limits[0].spent(who), Some(100.0), "nothing comes back");
        // A prompt of 120 and an answer of thirty: fifty beyond the size.
        true_up(&limits, takes, 120, 30, || MINUTE);
        assert_eq!(limits[0].spent(who), Some(150.0), "the rest is taken");
        let gives = Charged::again(&limits, 0, who, 100, true);
        assert_eq!(gives.made(), Again::Sized);
        true_up(&limits, gives, 40, 10, || MINUTE);
        assert_eq!(limits[0].spent(who), Some(100.0), "this one gives back");
    }
}

/// The word of a first decision names the limits of tokens that charged
/// the request, and no other: not a limit of requests alone, not a limit
/// that had no room and took nothing, and not a limit by tenant for a
/// request that states no tenant. The word made again names every limit of
/// tokens that can read the request. An end moves the limits of its word
/// alone.
#[test]
fn a_word_names_the_limits_of_tokens_that_charged_its_request() {
    // Ten requests a minute are enforced. Five tokens a tenant are
    // counted: no room for the request. A thousand tokens a minute are
    // enforced, and a thousand a tenant are counted.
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

    // A request that states no tenant passes a limit by tenant uncounted.
    let passed = judge_marking(&limits, NOBODY, 100, MINUTE, |_| ())
        .expect("no limit that enforces refuses");
    assert_eq!(passed, 0b0101);
    let word = Charged::first(&limits, 0, passed, NOBODY, 100);
    assert_eq!(word.limits(), 0b0100);
    let again = Charged::again(&limits, 0, NOBODY, 100, false);
    assert_eq!(again.limits(), 0b0100, "no limit by tenant reads it");

    // A request that no limit of tokens charged takes the word of none.
    let counted = [Limit::new(RateLimitBy::Admission, Some(10), None, 1.0)];
    let passed = judge_marking(&counted, a, 100, MINUTE, |_| ()).expect("counted alone");
    assert_eq!(passed, 0b1);
    assert_eq!(Charged::first(&counted, 0, passed, a, 100), Charged::NONE);
    assert_eq!(Charged::again(&counted, 0, a, 100, true), Charged::NONE);
    assert_eq!(Charged::again(&counted, 0, a, 100, false), Charged::NONE);
}

/// A new tenant that passes a full table uncounted is charged nothing, so
/// its word names no limit and its end is never read.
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

/// One limit of sixty tokens a minute a tenant, enforced, whose table
/// filled and then passed a new tenant uncounted, with forty tokens: that
/// tenant is returned beside it. The upkeep's pass has dropped every
/// counter since, so the table counts whoever comes next.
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

/// The end of a word made again gives back nothing that another request
/// took. A request's first decision passes a full table uncounted, so it
/// takes nothing of its tenant's limit, and it takes a ticket. The upkeep
/// drops the counters that have filled again, and another request of the
/// tenant is charged forty tokens. At its ticket's turn the request states
/// its forty again and ends at ten and five. Its word gives back, as a
/// turn's does under the document that issued the ticket. It names the
/// limit, and the shard that passed its tenant uncounted gives it nothing:
/// the other request's forty stand whole. What the request uses beyond its
/// size is taken there as ever, and the word of a first decision settles
/// both ways there.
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
    // A prompt of fifty tokens and an answer of ten: twenty beyond the size.
    true_up(&limits, retry, 50, 10, || 3 * MINUTE);
    assert_eq!(limits[0].spent(late), Some(60.0), "a debt is taken");
    // The other request's own word names the limit that charged it.
    true_up(&limits, other, 10, 5, || 3 * MINUTE);
    assert_eq!(
        limits[0].spent(late),
        Some(35.0),
        "it is given its own back"
    );
}

/// The rule is the shard's that passed a tenant uncounted, and no other
/// shard's: a tenant whose shard has counted every tenant is given back
/// what its request was charged too much, at its ticket's turn.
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

/// A word made again that gives back settles both ways where its limit
/// has passed nobody uncounted, as the word of a first decision does: a
/// request whose estimate was high is given the rest back at its ticket's
/// turn, and one that used more is charged the rest. So it is under a
/// limit by admission always, and in a table by tenant that has counted
/// every tenant.
#[test]
fn a_word_made_again_settles_both_ways_where_nobody_passed_uncounted() {
    let by_tenant = [Limit::new(RateLimitBy::Tenant, None, Some(1_000), 1.0).enforcing(true)];
    for (limits, who) in [(a_minute(1_000), NOBODY), (by_tenant, tenant(1))] {
        let _failed = charged(&limits, who, 100, MINUTE);
        let retry = Charged::again(&limits, 0, who, 100, true);
        // A prompt of forty tokens and an answer of ten: fifty under the size.
        true_up(&limits, retry, 40, 10, || MINUTE);
        assert_eq!(limits[0].spent(who), Some(50.0), "the rest is given back");
        // A prompt of 120 and an answer of thirty: fifty beyond the size.
        true_up(&limits, retry, 120, 30, || MINUTE);
        assert_eq!(limits[0].spent(who), Some(100.0), "the rest is taken");
    }
}

/// An end that moves no counter reads no clock: one that states no count,
/// and one whose two counts meet the charge. The instant is asked once,
/// for the end that moves a counter.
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
    // Seventy tokens of the prompt and thirty of the answer meet the charge.
    true_up(&limits, word, 70, 30, clock);
    assert_eq!(reads.get(), 0, "neither end moves a counter");
    true_up(&limits, word, 0, 30, clock);
    assert_eq!(
        reads.get(),
        1,
        "the end that moves one reads the clock once"
    );
}

/// An end that comes behind the drop of its tenant's counter gives nothing
/// back: a tenant with no counter has its whole budget, and no counter is
/// made for it. An end that leaves a debt takes a counter for the debt,
/// and the upkeep's pass drops it once the refill has paid.
#[test]
fn a_late_end_gives_nothing_to_a_dropped_counter_and_a_debt_takes_one() {
    let limits = [Limit::new(RateLimitBy::Tenant, None, Some(1_000), 1.0)];
    let a = tenant(1);
    let word = charged(&limits, a, 100, MINUTE);
    limits[0].sweep(11 * MINUTE);
    assert_eq!(limits[0].held(), 0, "the counter has filled again");
    true_up(&limits, word, 40, 10, || 11 * MINUTE);
    assert_eq!((limits[0].held(), limits[0].spent(a)), (0, None));
    // A prompt of a hundred and an answer of 250: the debt alone is new.
    true_up(&limits, word, 100, 250, || 11 * MINUTE);
    assert_eq!((limits[0].held(), limits[0].spent(a)), (1, Some(250.0)));
    // A quarter of the budget fills again in fifteen seconds.
    limits[0].sweep(11 * MINUTE + 10 * SECOND);
    assert_eq!(limits[0].held(), 1, "a tenant in debt keeps its counter");
    limits[0].sweep(12 * MINUTE);
    assert_eq!(limits[0].held(), 0);
}

/// A word takes sixteen bytes, and the word of no limit is the default.
#[test]
fn a_word_takes_sixteen_bytes() {
    assert_eq!(size_of::<Charged>(), 16);
    assert_eq!(Charged::default(), Charged::NONE);
    assert!(!Charged::NONE.any());
}

/// A counter settles by the rule of the SMG gateway's own limiter, whose
/// bucket keeps what is left: behind its refill it settles
/// `available = min(available - delta, capacity)`, so a settlement can
/// leave a debt and never more than the capacity. A counter here keeps
/// what was spent. The numbers of that limiter's own case stand first: of
/// 600 tokens, 100 are reserved, 50 more are settled, and 1,000 are
/// refunded. Then the two rules are held to one answer over debts,
/// refunds and a full bucket.
#[test]
fn a_counter_settles_by_the_gateway_limiters_rule() {
    let budget = Budget::of([None, Some(600), None, None, None], 1.0);
    let [_, tokens, ..] = budget.0;
    let left = |counter: &Counter<PLAIN>| tokens.whole - counter.spent[1];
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
            let available = tokens.whole - spent;
            let settled = (available - delta).min(tokens.whole);
            assert_eq!(left(&counter), settled, "spent {spent}, delta {delta}");
        }
    }
}
