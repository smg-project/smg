//! Burst duration limits how much can accumulate while idle without changing the refill rate.

use super::{at_default::hint, kinds::A_MICRO, *};

/// Requests and tokens are per minute. `seconds` sets the burst capacity.
fn bursting(requests: Option<u32>, tokens: Option<u32>, seconds: u32) -> Limit {
    let limit = Limit::new(RateLimitBy::Admission, requests, tokens, 1.0);
    limit.bursting(seconds).enforcing(true)
}

fn through(limit: &Limit, asks: usize, now: u64) -> usize {
    (0..asks).filter(|_| hint(limit, 0, now).is_none()).count()
}

/// Omitting the burst duration gives the same capacity as specifying 60 seconds.
#[test]
fn a_wave_behind_a_quiet_spell_passes_what_the_bucket_holds_and_no_more() {
    let short = bursting(Some(600), None, 1);
    assert_eq!(through(&short, 1_000, MINUTE), 10, "a full bucket of ten");
    assert_eq!(hint(&short, 0, MINUTE), Some(1), "the next waits a second");
    assert_eq!(through(&short, 1_000, MINUTE + SECOND), 10);
    assert_eq!(
        through(&short, 1_000, MINUTE + 31 * SECOND),
        10,
        "half a minute of quiet fills the bucket and no more"
    );
    let waves = (32..92).map(|second| through(&short, 1_000, MINUTE + second * SECOND));
    assert_eq!(waves.sum::<usize>(), 600, "a minute's amount in a minute");
    let stated_none = Limit::new(RateLimitBy::Admission, Some(600), None, 1.0).enforcing(true);
    for whole in [bursting(Some(600), None, 60), stated_none] {
        assert_eq!(through(&whole, 1_000, MINUTE), 600);
        assert_eq!(through(&whole, 1_000, MINUTE + SECOND), 10);
    }
}

/// After repaying the debt, refill must cover the next prompt up to the bucket's capacity.
#[test]
fn a_prompt_larger_than_the_bucket_passes_a_full_bucket_and_leaves_a_debt() {
    // At 6,000 tokens per minute a one-second bucket holds 100 tokens.
    let limit = bursting(None, Some(6_000), 1);
    assert_eq!(hint(&limit, 800, MINUTE), None, "eight buckets' worth");
    assert_eq!(limit.spent(NOBODY), Some(800.0), "taken whole");
    // Seven seconds repay the 700-token debt but leave no tokens available.
    for tokens in [1, 100, 800] {
        assert_eq!(hint(&limit, tokens, MINUTE), Some(8), "{tokens} tokens");
    }
    // At 7.5 seconds only 50 tokens are available. The remaining half-second rounds up.
    let later = MINUTE + 7 * SECOND + SECOND / 2;
    assert_eq!(hint(&limit, 100, later), Some(1));
    assert_eq!(hint(&limit, 10, later), None);
    let full = later + SECOND;
    assert_eq!(hint(&limit, 100, full), None);
    assert_eq!(hint(&limit, 1, full), Some(1));
    assert_eq!(limit.tally(), ([3, 5, 0, 0, 0], 1));
}

/// Exceeding the minute's amount spends nothing and rules out a retry. At exactly that
/// amount a full one-second bucket admits the request but has no spare tokens at 59 seconds.
#[test]
fn a_request_over_a_minutes_amount_is_refused_under_a_short_bucket_too() {
    let limit = bursting(None, Some(6_000), 1);
    assert_eq!(hint(&limit, 6_001, MINUTE), Some(0), "no retry helps");
    assert_eq!(limit.spent(NOBODY), Some(0.0), "nothing taken");
    assert_eq!(hint(&limit, 6_000, MINUTE), None, "a minute's amount");
    assert_eq!(limit.spent(NOBODY), Some(6_000.0), "taken whole");
    assert_eq!(hint(&limit, 1, MINUTE), Some(60));
    assert_eq!(
        hint(&limit, 1, MINUTE + 59 * SECOND),
        Some(1),
        "the bucket's own hundred are still spent"
    );
    assert_eq!(hint(&limit, 1, 2 * MINUTE), None);
    assert_eq!(limit.tally(), ([2, 3, 0, 0, 0], 1));
}

#[test]
fn a_limit_that_counts_alone_judges_by_the_same_bucket() {
    let limit = Limit::new(RateLimitBy::Admission, Some(600), Some(6_000), 1.0).bursting(1);
    assert_eq!(limit.passes(1_000, MINUTE), 10);
    assert_eq!(limit.tally(), ([10, 0, 990, 0, 0], 1));
    let later = MINUTE + 2 * SECOND;
    assert_eq!(limit.charge(NOBODY, 800, later, |_| ()), Answer::Passed);
    assert_eq!(limit.charge(NOBODY, 1, later, |_| ()), Answer::WouldRefuse);
    let full = 2 * MINUTE;
    assert_eq!(
        limit.charge(NOBODY, 6_001, full, |_| ()),
        Answer::WouldRefuse,
        "over a minute's amount, at a full bucket"
    );
    assert_eq!(limit.charge(NOBODY, 6_000, full, |_| ()), Answer::Passed);
}

/// Half of 600 requests per minute gives five per second and ten slots for two seconds of burst.
#[test]
fn a_share_scales_the_bucket_with_its_amount() {
    let limit = Limit::new(RateLimitBy::Admission, Some(600), None, 0.5).bursting(2);
    assert_eq!(limit.passes(1_000, MINUTE), 10);
    assert_eq!(limit.passes(1_000, MINUTE + SECOND), 5);
}

/// The 60-second bucket must match the amount bit for bit even for fractional shares.
#[test]
fn a_bucket_of_a_whole_count_holds_it_and_sixty_seconds_are_the_amount_to_the_bit() {
    for held in 1..=60_u8 {
        let (seconds, held) = (u32::from(held), usize::from(held));
        let a_second = bursting(Some(60), None, seconds);
        assert_eq!(through(&a_second, 100, MINUTE), held, "{seconds}");
        let ten_a_second = bursting(Some(600), None, seconds);
        assert_eq!(
            through(&ten_a_second, 1_000, MINUTE),
            10 * held,
            "{seconds}"
        );
    }
    // At 3 requests per minute and a 0.01 share, multiplying then dividing by 60 changes bits.
    for stated in 1..=2_000 {
        for share in [0.01, 0.1, 0.3, 0.7, 1.0] {
            let whole = || Budget::of([Some(stated), None, None, None, None, None], share);
            let [amount, ..] = whole().0;
            let [sixty, ..] = whole().bursting(60).0;
            assert_eq!(
                sixty.bucket.get().to_bits(),
                amount.whole.get().to_bits(),
                "{stated} at a share of {share}"
            );
            let [one, ..] = whole().bursting(1).0;
            assert!(one.bucket.get() < amount.whole.get(), "{stated} at {share}");
            assert_eq!(one.a_micro.get().to_bits(), amount.a_micro.get().to_bits());
        }
    }
}

/// The new burst applies immediately. Refill must bring prior spend down to the shorter
/// bucket's capacity before even a zero-token request can pass.
#[test]
fn a_pushed_limit_takes_its_own_bucket_and_keeps_what_was_spent() {
    // A token a microsecond: a second of burst holds a million.
    let standing = bursting(None, Some(A_MICRO), 60);
    assert_eq!(hint(&standing, A_MICRO / 2, MINUTE), None, "half a minute");
    let short = bursting(None, Some(A_MICRO), 1);
    short.succeed(&standing);
    // Of the 30 million tokens spent, 29 million exceed the new capacity and take 29 s to repay.
    assert_eq!(hint(&short, 0, MINUTE), Some(29));
    assert_eq!(hint(&short, 0, MINUTE + 28 * SECOND), Some(1));
    let paid = MINUTE + 29 * SECOND;
    assert_eq!(hint(&short, 0, paid), None);
    // Restoring a full minute makes the remaining budget available immediately.
    let whole = bursting(None, Some(A_MICRO), 60);
    whole.succeed(&short);
    assert_eq!(hint(&whole, A_MICRO - 1_000_000, paid), None);
    assert_eq!(hint(&whole, 1, paid), Some(1));
}
