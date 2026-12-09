//! The cases of a limit that states its seconds of burst: what a bucket
//! holds of its amount, the wave it passes behind a quiet spell, a request
//! larger than the bucket and the debt it leaves, and a request over a
//! whole minute's amount.

use super::{
    at_default::hint,
    trued::{charged, spent, true_up},
    *,
};

/// A limit of `requests` requests and `tokens` tokens a minute. Its buckets
/// hold `seconds` of those amounts.
fn bursting(requests: Option<u32>, tokens: Option<u32>, seconds: u32) -> Limit {
    Limit::new([requests, tokens, None], 1.0).bursting(seconds)
}

/// A wave behind a quiet spell passes what the bucket holds and no more:
/// ten requests of six hundred a minute under one second of burst. The
/// amount keeps its sum: a second gives ten back, and sixty waves a second
/// apart pass the minute's six hundred. A limit of sixty seconds, and one
/// that states none, pass the six hundred at once.
#[test]
fn a_wave_behind_a_quiet_spell_passes_what_the_bucket_holds_and_no_more() {
    let short = bursting(Some(600), None, 1);
    assert_eq!(short.passes(1_000, MINUTE), 10, "a full bucket of ten");
    assert_eq!(hint(&short, 0, MINUTE), Some(1), "the next waits a second");
    assert_eq!(short.passes(1_000, MINUTE + SECOND), 10);
    assert_eq!(
        short.passes(1_000, MINUTE + 31 * SECOND),
        10,
        "half a minute of quiet fills the bucket and no more"
    );
    let waves = (32..92).map(|second| short.passes(1_000, MINUTE + second * SECOND));
    assert_eq!(waves.sum::<usize>(), 600, "a minute's amount in a minute");
    let stated_none = Limit::new([Some(600), None, None], 1.0);
    for whole in [bursting(Some(600), None, 60), stated_none] {
        assert_eq!(whole.passes(1_000, MINUTE), 600);
        assert_eq!(whole.passes(1_000, MINUTE + SECOND), 10);
    }
}

/// A request that asks more than the bucket holds, and no more than a
/// minute's amount, passes a full bucket and takes its whole ask. The
/// bucket then owes what crossed it: the next request waits until the
/// refill has paid that and the bucket has room for it. A request of the
/// bucket's size, and one larger, wait for the bucket full.
#[test]
fn a_prompt_larger_than_the_bucket_passes_a_full_bucket_and_leaves_a_debt() {
    // Six thousand tokens a minute under one second of burst: a bucket of
    // a hundred, which fills a hundred a second.
    let limit = bursting(None, Some(6_000), 1);
    assert_eq!(hint(&limit, 800, MINUTE), None, "eight buckets' worth");
    assert_eq!(limit.spent(NOBODY), Some(800.0), "taken whole");
    // Seven hundred are owed. Each of these needs more room than the
    // seventh second leaves: eight seconds.
    for tokens in [1, 100, 800] {
        assert_eq!(hint(&limit, tokens, MINUTE), Some(8), "{tokens} tokens");
    }
    // Seven and a half seconds on fifty are still spent. A request of the
    // bucket's size waits half a second more, counted as one, and one of
    // ten tokens has room.
    let later = MINUTE + 7 * SECOND + SECOND / 2;
    assert_eq!(hint(&limit, 100, later), Some(1));
    assert_eq!(hint(&limit, 10, later), None);
    // A second later the bucket is full: it holds its hundred and no more.
    let full = later + SECOND;
    assert_eq!(hint(&limit, 100, full), None);
    assert_eq!(hint(&limit, 1, full), Some(1));
    assert_eq!(limit.tally(), ([3, 5, 0], 0));
}

/// A request that asks more than a whole minute's amount is refused under
/// every bucket with the hint that no retry helps, and takes nothing. A
/// request of the minute's amount itself passes a full bucket, and the
/// bucket has room again a minute less its own second later.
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
    assert_eq!(limit.tally(), ([2, 3, 0], 0));
}

/// A host's share scales the bucket with its amount: half of six hundred
/// a minute under two seconds of burst holds ten, and fills five a second.
#[test]
fn a_share_scales_the_bucket_with_its_amount() {
    let limit = Limit::new([Some(600), None, None], 0.5).bursting(2);
    assert_eq!(limit.passes(1_000, MINUTE), 10);
    assert_eq!(limit.passes(1_000, MINUTE + SECOND), 5);
}

/// A bucket of a whole count holds that count under every number of
/// seconds: a request a second holds as many requests as seconds, and ten
/// a second ten times as many. A bucket of sixty seconds is its amount to
/// the bit, under a share that makes no whole amount too.
#[test]
fn a_bucket_of_a_whole_count_holds_it_and_sixty_seconds_are_the_amount_to_the_bit() {
    for held in 1..=60_u8 {
        let (seconds, held) = (u32::from(held), usize::from(held));
        let a_second = bursting(Some(60), None, seconds);
        assert_eq!(a_second.passes(100, MINUTE), held, "{seconds}");
        let ten_a_second = bursting(Some(600), None, seconds);
        assert_eq!(ten_a_second.passes(1_000, MINUTE), 10 * held, "{seconds}");
    }
    // Three requests a minute at a share of a hundredth are one such amount:
    // their product with sixty, over sixty, is another number.
    for stated in 1..=2_000 {
        for share in [0.01, 0.1, 0.3, 0.7, 1.0] {
            // The first amount of the budget, as built or under `seconds`
            // of burst.
            let first = |seconds: Option<u32>| {
                let budget = Budget::of([Some(stated), None, None], share);
                if let Some(seconds) = seconds {
                    budget.bursting(seconds);
                }
                let [amount, ..] = budget.0;
                amount
            };
            let (amount, sixty, one) = (first(None), first(Some(60)), first(Some(1)));
            assert_eq!(
                sixty.bucket.get().to_bits(),
                amount.whole.get().to_bits(),
                "{stated} at a share of {share}"
            );
            assert!(one.bucket.get() < amount.whole.get(), "{stated} at {share}");
            assert_eq!(one.a_micro.get().to_bits(), amount.a_micro.get().to_bits());
        }
    }
}

/// A pushed document's limit takes its own seconds of burst at once and
/// keeps what the standing limit spent, as it takes a changed amount. A
/// counter that spent more than the shorter bucket holds has no room
/// until the refill has paid it down to the bucket.
#[test]
fn a_pushed_limit_takes_its_own_bucket_and_keeps_what_was_spent() {
    // A token a microsecond: a second of burst holds a million.
    let standing = bursting(None, Some(A_MICRO), 60);
    assert_eq!(hint(&standing, A_MICRO / 2, MINUTE), None, "half a minute");
    let short = bursting(None, Some(A_MICRO), 1);
    short.succeed(&standing);
    // Thirty million are spent and the bucket holds one: twenty-nine
    // seconds pay the rest.
    assert_eq!(hint(&short, 0, MINUTE), Some(29));
    assert_eq!(hint(&short, 0, MINUTE + 28 * SECOND), Some(1));
    let paid = MINUTE + 29 * SECOND;
    assert_eq!(hint(&short, 0, paid), None);
    // Pushed back, the bucket of the whole minute has room for the rest of
    // the amount at once.
    let whole = bursting(None, Some(A_MICRO), 60);
    whole.succeed(&short);
    assert_eq!(hint(&whole, A_MICRO - 1_000_000, paid), None);
    assert_eq!(hint(&whole, 1, paid), Some(1));
}

/// The output bucket holds its seconds of burst. A request waits until
/// the refill brings the output spent down to that bucket.
#[test]
fn the_output_bucket_holds_its_seconds_and_a_debt_is_paid_down_to_it() {
    let output = |seconds| [Limit::new([None, None, Some(A_MICRO)], 1.0).bursting(seconds)];
    let limits = output(6);
    let word = charged(&limits, NOBODY, 0, MINUTE);
    true_up(&limits, word, 0, A_MICRO / 2, || MINUTE);
    assert_eq!(
        judge_marking(&limits, NOBODY, 0, MINUTE),
        Err(out_of(LimitAmount::OutputTokens, 24))
    );
    assert_eq!(
        judge_marking(&limits, NOBODY, 0, MINUTE + 23 * SECOND),
        Err(out_of(LimitAmount::OutputTokens, 1))
    );
    assert_eq!(
        judge_marking(&limits, NOBODY, 0, MINUTE + 24 * SECOND),
        Ok(1)
    );
    assert_eq!(
        limits[0].spent_of(NOBODY, LimitAmount::OutputTokens),
        Some(f64::from(A_MICRO / 10)),
        "the bucket's six million"
    );

    let whole = output(60);
    let word = charged(&whole, NOBODY, 0, MINUTE);
    true_up(&whole, word, 0, A_MICRO / 2, || MINUTE);
    assert_eq!(judge_marking(&whole, NOBODY, 0, MINUTE), Ok(1));
}

/// A request over a minute's tokens names that amount, even where the
/// output has room. A request at the bound spends the whole amount.
#[test]
fn a_request_over_a_minutes_amount_names_its_budget_under_a_short_bucket() {
    let limits = [Limit::new([None, Some(6_000), Some(1_000_000)], 1.0).bursting(1)];
    assert_eq!(
        judge_marking(&limits, NOBODY, 6_001, MINUTE),
        Err(out_of(LimitAmount::Tokens, 0))
    );
    assert_eq!(spent(&limits[0]), [0.0; EVERY], "nothing taken");
    assert_eq!(judge_marking(&limits, NOBODY, 6_000, MINUTE), Ok(1));
    assert_eq!(
        judge_marking(&limits, NOBODY, 10, MINUTE),
        Err(out_of(LimitAmount::Tokens, 60))
    );
    assert_eq!(limits[0].read().refused, [0, 2, 0]);
}
