//! A limit by kind at the ends of a retry that states no size, and the
//! spending of each kind that a successor keeps.

use super::*;

/// A limit by admission in `enforce` that fills one of each amount again
/// in each microsecond, so the cases' refills are whole numbers.
fn every_kind() -> [Limit; 1] {
    let a_micro = Some(60_000_000);
    let limit = Limit::new(RateLimitBy::Admission, a_micro, a_micro, 1.0);
    [limit.with_kinds([a_micro; 4], 1.0).enforcing(true)]
}

/// What the one counter of a limit by admission has spent of each amount,
/// in the order of [`AMOUNTS`].
fn spent(limit: &Limit) -> [f64; 6] {
    AMOUNTS.map(|amount| limit.spent_of(NOBODY, amount).expect("an amount it keeps"))
}

/// The first decision, at `now`, of a body of `tokens` tokens with
/// `cached` of them estimated as held in a cache.
fn estimated(limits: &[Limit], tokens: u32, cached: u32, now: u64) -> Charged {
    let held = Held::of(tokens, cached);
    let passed = judge_estimated(limits, NOBODY, held, now, |_| ()).expect("the limits have room");
    Charged::first(limits, 0, passed, NOBODY, tokens).holding(held.cached())
}

/// The good end at `now` of `word`, stating its prompt, the cached part
/// of it and its output.
fn ended(limits: &[Limit], word: Charged, counts: (u32, u32, u32), now: u64) {
    let (tokens_in, tokens_cached, tokens_out) = counts;
    let counts = EndCounts {
        tokens_in,
        tokens_out,
        tokens_cached,
    };
    true_up(limits, true, word, counts, || now);
}

#[test]
fn a_retry_that_states_no_size_moves_only_the_output_in_each_kind() {
    let limits = every_kind();
    let _first = estimated(&limits, 60, 40, MINUTE);
    assert_eq!(spent(&limits[0]), [1.0, 60.0, 0.0, 20.0, 40.0, 60.0]);
    let retry = Charged::again(&limits, 0, NOBODY, 0, false);
    assert!(retry.any(), "the retry's word reads the limit");
    ended(&limits, retry, (80, 50, 20), MINUTE);
    assert_eq!(
        spent(&limits[0]),
        [1.0, 80.0, 20.0, 20.0, 40.0, 60.0],
        "the first charge stands in each input budget"
    );
}

#[test]
fn a_retry_that_states_no_size_tells_its_prompts_tokens_at_its_good_end() {
    let limits = every_kind();
    let _first = estimated(&limits, 60, 40, MINUTE);
    let retry = Charged::again(&limits, 0, NOBODY, 0, false);
    ended(&limits, retry, (80, 50, 20), MINUTE);
    assert_eq!(
        limits[0].read().told,
        Some([30, 50, 20]),
        "the series counts the uncached, cached and output tokens of a charged request's good end"
    );
    ended(&limits, retry, (80, 50, 0), MINUTE);
    assert_eq!(
        limits[0].read().told,
        Some([60, 100, 20]),
        "an end with no output tells its prompt too"
    );
}

#[test]
fn a_retry_that_states_no_size_and_ends_with_no_output_moves_no_budget() {
    let limits = every_kind();
    let _first = estimated(&limits, 60, 40, MINUTE);
    let charged = spent(&limits[0]);
    let retry = Charged::again(&limits, 0, NOBODY, 0, false);
    ended(&limits, retry, (80, 50, 0), MINUTE);
    assert_eq!(
        spent(&limits[0]),
        charged,
        "the first charge stands in every budget"
    );
}

#[test]
fn a_successor_keeps_each_kinds_spending_refilled_since() {
    let standing = every_kind();
    let word = estimated(&standing, 60, 40, MINUTE);
    ended(&standing, word, (60, 40, 20), MINUTE);
    let next = every_kind();
    next[0].succeed(&standing[0]);
    assert_eq!(spent(&next[0]), [1.0, 80.0, 20.0, 20.0, 40.0, 60.0]);
    assert_eq!(next[0].read().told, Some([20, 40, 20]));
    // The engine trues up no request sent under the earlier spec: the
    // successor only refills what it took over.
    next[0].settle(MINUTE + 10);
    assert_eq!(spent(&next[0]), [0.0, 70.0, 10.0, 10.0, 30.0, 50.0]);
    assert_eq!(next[0].read().told, Some([20, 40, 20]));
}
