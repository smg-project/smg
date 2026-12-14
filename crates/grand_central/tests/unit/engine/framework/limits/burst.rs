//! The cases of a limit that states its seconds of burst: what a bucket
//! holds of its amount, the wave it passes behind a quiet spell, a request
//! larger than the bucket and the debt it leaves, and a request over a
//! whole minute's amount.

use super::{at_default::hint, kinds::A_MICRO, *};

/// A limit by admission in `enforce` of `requests` requests and `tokens`
/// tokens a minute, whose buckets hold `seconds` of them.
fn bursting(requests: Option<u32>, tokens: Option<u32>, seconds: u32) -> Limit {
    let limit = Limit::new(RateLimitBy::Admission, requests, tokens, 1.0);
    limit.bursting(seconds).enforcing(true)
}

/// How many of `asks` requests of no token `limit` charges at `now`, asked
/// one behind the other.
fn through(limit: &Limit, asks: usize, now: u64) -> usize {
    (0..asks).filter(|_| hint(limit, 0, now).is_none()).count()
}

/// A wave behind a quiet spell passes what the bucket holds and no more:
/// ten requests of six hundred a minute under one second of burst. The
/// amount keeps its sum: a second gives ten back, and sixty waves a second
/// apart pass the minute's six hundred. A limit of sixty seconds, and one
/// that states none, pass the six hundred at once.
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
    assert_eq!(limit.tally(), ([3, 5, 0, 0, 0], 1));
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
    assert_eq!(limit.tally(), ([2, 3, 0, 0, 0], 1));
}

/// A limit that counts alone judges by the same bucket. It counts the
/// wave past the bucket as requests it would refuse, passes a request
/// larger than the bucket from a full one, and would refuse one over a
/// minute's amount.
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

/// A host's share scales the bucket with its amount: half of six hundred
/// a minute under two seconds of burst holds ten, and fills five a second.
#[test]
fn a_share_scales_the_bucket_with_its_amount() {
    let limit = Limit::new(RateLimitBy::Admission, Some(600), None, 0.5).bursting(2);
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
        assert_eq!(through(&a_second, 100, MINUTE), held, "{seconds}");
        let ten_a_second = bursting(Some(600), None, seconds);
        assert_eq!(
            through(&ten_a_second, 1_000, MINUTE),
            10 * held,
            "{seconds}"
        );
    }
    // Three requests a minute at a share of a hundredth are one such amount:
    // their product with sixty, over sixty, is another number.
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
