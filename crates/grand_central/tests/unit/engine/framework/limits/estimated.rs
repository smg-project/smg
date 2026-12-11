//! The cases of the estimate at the decision: a request of whose body the
//! engine estimates a cached part is charged that part in the cached
//! budget and the rest in the uncached one, its end corrects each by what
//! its decision charged, the look ahead of the estimate asks the amounts
//! that need none, and the word of the charge keeps the part in sixteen
//! bits.

use std::mem::size_of;

use super::*;

/// A limit by admission in `enforce` that states `requests` and `tokens`
/// for a minute, and for the kinds what `kinds` states: the output's
/// tokens, the uncached input's and the cached input's, and no budget of
/// the whole input.
fn by_kind(plain: (Option<u32>, Option<u32>), kinds: [Option<u32>; 3]) -> Limit {
    let (requests, tokens) = plain;
    let [output, uncached, cached] = kinds;
    let limit = Limit::new(RateLimitBy::Admission, requests, tokens, 1.0);
    limit
        .with_kinds([output, uncached, cached, None], 1.0)
        .enforcing(true)
}

/// Whether a limit of `limits` that enforces keeps the request out ahead
/// of its estimate ([`look_ahead`]). No limit of these cases awaits a
/// count of hosts.
fn lacks_ahead(limits: &[Limit], tenant: u64, tokens: u32, now: u64) -> bool {
    look_ahead(limits, tenant, tokens, now) == Look::KeptOut
}

/// The word of the request of no tenant with `tokens` tokens, `cached` of
/// them held by the engine's estimate, that `limits` pass at `now`, its
/// first decision: the request is charged there.
fn estimated(limits: &[Limit], tokens: u32, cached: u32, now: u64) -> Charged {
    let held = Held::of(tokens, cached);
    let passed = judge_estimated(limits, NOBODY, held, now, |_| ()).expect("the limits have room");
    Charged::first(limits, 0, passed, NOBODY, tokens).holding(held.cached())
}

/// The good end, at `now`, of the request that `limits` charged under
/// `word`: it states `tokens_in` tokens of its prompt, `tokens_cached` of
/// them from a cache, and `tokens_out` of its answer.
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

/// What that counter has spent of its two parts of the input: the uncached
/// input's tokens, then the cached input's.
fn inputs(limit: &Limit) -> [f64; 2] {
    let [.., uncached, cached, _] = spent(limit);
    [uncached, cached]
}

/// The refusal of a request that `amount` keeps out for `secs` seconds.
const fn out_of(amount: LimitAmount, secs: u16) -> NoRoom {
    NoRoom {
        retry_after_secs: secs,
        amount: Some(amount),
    }
}

/// A decision that estimates a cached part charges it to the cached
/// budget, and the rest of the body to the uncached one. So three bodies
/// pass an uncached budget that two of them would fill whole. A body
/// charged with no estimate still counts whole, and a part that the cached
/// budget has no room for is refused under that amount, with nothing
/// taken.
#[test]
fn a_decision_charges_its_estimate_as_cached_and_the_rest_as_uncached() {
    // A hundred uncached tokens a minute, and five hundred cached.
    let limits = [by_kind((None, None), [None, Some(100), Some(500)])];
    // Three bodies of sixty tokens, fifty of each held: ten uncached each.
    for _ in 0..3 {
        let word = estimated(&limits, 60, 50, MINUTE);
        assert_eq!(word.cached(), 50, "the word keeps the part");
    }
    assert_eq!(spent(&limits[0]), [3.0, 180.0, 0.0, 30.0, 150.0, 180.0]);
    // A body of eighty with no estimate lacks ten uncached tokens, which a
    // tenth of a minute fills.
    assert_eq!(
        judge_marking(&limits, NOBODY, 80, MINUTE, |_| ()),
        Err(out_of(LimitAmount::UncachedTokens, 6))
    );
    // A part of four hundred: the cached budget lacks fifty of them.
    let held = Held::of(410, 400);
    assert_eq!(
        judge_estimated(&limits, NOBODY, held, MINUTE, |_| ()),
        Err(out_of(LimitAmount::CachedTokens, 6))
    );
    assert_eq!(
        spent(&limits[0]),
        [3.0, 180.0, 0.0, 30.0, 150.0, 180.0],
        "nothing taken"
    );
    let counts = limits[0].read();
    assert_eq!(counts.results, [3, 2, 0, 0, 0]);
    assert_eq!(counts.refused, [0, 0, 0, 1, 1, 0]);
}

/// A good end corrects each input budget by what its decision charged it:
/// whatever the estimate said, both stand at the worker's counts, as
/// behind a decision that took none. An estimate over the worker's count
/// gives the cached budget the difference back, and the uncached one
/// takes it. An end that states its output alone leaves both input budgets
/// as the decision charged them.
#[test]
fn an_end_corrects_each_input_budget_by_what_its_decision_charged() {
    let limits = [by_kind(
        (None, Some(1_000)),
        [Some(300), Some(1_000), Some(500)],
    )];
    let word = estimated(&limits, 60, 40, MINUTE);
    assert_eq!(spent(&limits[0]), [1.0, 60.0, 0.0, 20.0, 40.0, 60.0]);
    // A prompt of eighty tokens, fifty of them cached, and an answer of
    // twenty.
    ended(&limits, word, (80, 50, 20), MINUTE);
    assert_eq!(spent(&limits[0]), [1.0, 100.0, 20.0, 30.0, 50.0, 80.0]);
    assert_eq!(limits[0].read().told, Some([30, 50, 20]));

    // The whole body estimated as cached, and ten tokens read from a cache.
    let word = estimated(&limits, 60, 60, MINUTE);
    assert_eq!(spent(&limits[0]), [2.0, 160.0, 20.0, 30.0, 110.0, 140.0]);
    ended(&limits, word, (60, 10, 0), MINUTE);
    assert_eq!(spent(&limits[0]), [2.0, 160.0, 20.0, 80.0, 60.0, 140.0]);

    let word = estimated(&limits, 60, 40, MINUTE);
    ended(&limits, word, (0, 7, 20), MINUTE);
    assert_eq!(spent(&limits[0]), [3.0, 240.0, 40.0, 100.0, 100.0, 200.0]);
}

/// The look ahead of an estimate asks each limit that enforces for the
/// amounts that need none: the requests, and the tokens of every kind
/// together. It asks no kind for a part of the body, so a body that would
/// not fit the uncached budget whole passes it. It counts nothing and
/// takes nothing. A kind's budget in debt keeps a request out there:
/// whatever part it asks finds no room. A limit that does not enforce is
/// not asked, a request that states no tenant passes a limit by tenant,
/// and a tenant with no counter has its whole budget and takes no place.
#[test]
fn the_look_asks_what_needs_no_estimate_and_takes_nothing() {
    // Two requests and a hundred tokens a minute, fifty of them uncached
    // and fifty cached.
    let limits = [by_kind((Some(2), Some(100)), [None, Some(50), Some(50)])];
    assert!(!lacks_ahead(&limits, NOBODY, 60, MINUTE));
    assert!(
        lacks_ahead(&limits, NOBODY, 101, MINUTE),
        "over the tokens of every kind"
    );
    assert_eq!(limits[0].tally(), ([0, 0, 0, 0, 0], 1), "nothing counted");
    let _first = estimated(&limits, 60, 30, MINUTE);
    assert!(
        lacks_ahead(&limits, NOBODY, 60, MINUTE),
        "sixty and sixty are over a hundred"
    );
    assert!(!lacks_ahead(&limits, NOBODY, 40, MINUTE));
    let _second = estimated(&limits, 40, 20, MINUTE);
    assert!(
        lacks_ahead(&limits, NOBODY, 0, MINUTE),
        "the third request of two"
    );
    assert_eq!(
        spent(&limits[0]),
        [2.0, 100.0, 0.0, 50.0, 50.0, 100.0],
        "nothing taken"
    );
    assert_eq!(limits[0].tally(), ([2, 0, 0, 0, 0], 1));

    // Forty cached tokens a minute. An end of sixty takes them into debt.
    let limits = [by_kind((None, None), [None, None, Some(40)])];
    let word = estimated(&limits, 60, 30, MINUTE);
    assert!(!lacks_ahead(&limits, NOBODY, 1, MINUTE));
    ended(&limits, word, (60, 60, 0), MINUTE);
    assert_eq!(inputs(&limits[0]), [0.0, 60.0]);
    assert!(lacks_ahead(&limits, NOBODY, 1, MINUTE), "a kind in debt");

    let logged = [Limit::new(RateLimitBy::Admission, Some(1), None, 1.0)];
    assert_eq!(logged[0].charge(NOBODY, 0, MINUTE, |_| ()), Answer::Passed);
    assert!(
        !lacks_ahead(&logged, NOBODY, 0, MINUTE),
        "a count-only limit refuses nothing"
    );

    let by_tenant = [Limit::new(RateLimitBy::Tenant, None, Some(100), 1.0).enforcing(true)];
    assert!(!lacks_ahead(&by_tenant, NOBODY, 500, MINUTE), "no tenant");
    assert!(lacks_ahead(&by_tenant, tenant(1), 101, MINUTE));
    assert!(!lacks_ahead(&by_tenant, tenant(1), 100, MINUTE));
    assert_eq!(by_tenant[0].held(), 0, "a look takes no place");
}

/// The whole input is asked the whole body behind an estimate, and ahead
/// of one as an amount that needs none: it takes no estimate itself.
#[test]
fn an_input_budget_is_asked_the_whole_body_ahead_of_and_behind_an_estimate() {
    // A hundred input tokens a minute, and no budget of either part.
    let limit = Limit::new(RateLimitBy::Admission, None, None, 1.0);
    let limits = [limit
        .with_kinds([None, None, None, Some(100)], 1.0)
        .enforcing(true)];
    assert!(!limits[0].takes_estimate(), "the whole input reads no part");
    let _first = estimated(&limits, 60, 50, MINUTE);
    assert_eq!(spent(&limits[0]), [1.0, 60.0, 0.0, 10.0, 50.0, 60.0]);
    assert!(lacks_ahead(&limits, NOBODY, 60, MINUTE), "sixty and sixty");
    assert!(!lacks_ahead(&limits, NOBODY, 40, MINUTE));
    // Twenty are missing, which a fifth of a minute fills.
    assert_eq!(
        judge_estimated(&limits, NOBODY, Held::of(60, 60), MINUTE, |_| ()),
        Err(out_of(LimitAmount::InputTokens, 12))
    );
}

/// A request that passes the look is charged by its one judge, and that
/// judge is its real test: where another request took the room between
/// the two, the charge refuses it under the amount that lacks, and takes
/// nothing.
#[test]
fn a_request_that_passes_the_look_may_be_refused_by_its_charge() {
    // Fifty uncached tokens a minute.
    let limits = [by_kind((None, None), [None, Some(50), None])];
    assert!(!lacks_ahead(&limits, NOBODY, 60, MINUTE));
    // Another request takes forty of them behind that look.
    let _other = estimated(&limits, 40, 0, MINUTE);
    // Twenty of the sixty are uncached by the estimate: ten are missing,
    // which a fifth of a minute fills.
    let held = Held::of(60, 40);
    assert_eq!(
        judge_estimated(&limits, NOBODY, held, MINUTE, |_| ()),
        Err(out_of(LimitAmount::UncachedTokens, 12))
    );
    assert_eq!(
        spent(&limits[0]),
        [1.0, 40.0, 0.0, 40.0, 0.0, 40.0],
        "nothing taken"
    );
    assert_eq!(limits[0].read().refused, [0, 0, 0, 1, 0, 0]);
}

/// The word of a charge keeps the cached part in sixteen bits, and stays
/// sixteen bytes. The part is exact under 65,536 tokens of body. At that
/// line it is a multiple of two tokens, and above it a multiple of two to
/// the power of the body's bits over sixteen: rounded down, by one part in
/// 32,768 of the body at the most, and never more than the body. A word
/// of no limit keeps no part, and neither does a word with no prompt part.
#[test]
fn a_word_keeps_its_cached_part_in_sixteen_bits() {
    assert_eq!(size_of::<Charged>(), 16);
    for (tokens, cached) in [(1, 1), (60, 40), (65_535, 1), (65_535, 65_535)] {
        assert_eq!(Held::of(tokens, cached).cached(), cached, "{tokens}");
    }
    assert_eq!(Held::of(65_536, 65_535).cached(), 65_534);
    assert_eq!(Held::of(65_536, 65_536).cached(), 65_536);
    assert_eq!(Held::of(200_000, 123_457).cached(), 123_456);
    assert_eq!(Held::of(u32::MAX, u32::MAX).cached(), 0xFFFF_0000);
    assert_eq!(Held::of(100, 250).cached(), 100, "held to the body");
    for tokens in [65_536, 65_537, 131_071, 131_072, 1_000_003, u32::MAX] {
        for cached in [1, tokens / 3, tokens - 1, tokens] {
            let kept = Held::of(tokens, cached).cached();
            let within = kept <= cached && cached - kept <= tokens / 32_768;
            assert!(within, "{kept} of {cached} in a body of {tokens}");
        }
    }

    let limits = [by_kind(
        (None, Some(1_000_000)),
        [None, Some(1_000_000), Some(1_000_000)],
    )];
    let word = estimated(&limits, 200_000, 123_457, MINUTE);
    assert_eq!(word.cached(), 123_456);
    assert_eq!(Charged::NONE.holding(5), Charged::NONE);
    let no_prompt = Charged::again(&limits, 0, NOBODY, 0, true).holding(5);
    assert_eq!(no_prompt.cached(), 0);
}

/// A body at the 65,536 line, and one above it: the decision charges the
/// rounded part as cached and the remainder as uncached, the dearer of the
/// two. The end gives back to the token what the decision charged: where
/// the worker read nothing from its cache the uncached budget stands at
/// the whole body and the cached one at nothing, and where the worker's
/// count is the estimate itself each stands at that count.
#[test]
fn a_long_bodys_end_gives_back_to_the_token_what_its_decision_charged() {
    for (tokens, cached) in [(65_536_u32, 65_535_u32), (200_001, 123_457)] {
        let limits = [by_kind(
            (None, None),
            [None, Some(4_000_000), Some(4_000_000)],
        )];
        let word = estimated(&limits, tokens, cached, MINUTE);
        let kept = word.cached();
        assert!(kept < cached, "{kept} of {cached}: rounded down");
        let charged = [f64::from(tokens - kept), f64::from(kept)];
        assert_eq!(inputs(&limits[0]), charged, "the remainder is uncached");
        ended(&limits, word, (tokens, 0, 0), MINUTE);
        assert_eq!(inputs(&limits[0]), [f64::from(tokens), 0.0]);

        let word = estimated(&limits, tokens, cached, MINUTE);
        ended(&limits, word, (tokens, cached, 0), MINUTE);
        let stands = [f64::from(2 * tokens - cached), f64::from(cached)];
        assert_eq!(inputs(&limits[0]), stands, "a body of {tokens}");
    }
}

/// A word made again states the cached part that its caller hands it, as
/// a ticket keeps it for its turn: the turn's end corrects each input
/// budget as the first word's would. A word that takes alone gives the
/// uncached budget nothing back, and its cached budget takes what the
/// worker read beyond the part. A retry is handed no part: the cached
/// budget takes the worker's whole count, as it did.
#[test]
fn a_word_made_again_states_the_part_it_is_handed() {
    let limits = [by_kind(
        (None, Some(1_000)),
        [Some(300), Some(1_000), Some(500)],
    )];
    let _first = estimated(&limits, 60, 40, MINUTE);
    let turn = Charged::again(&limits, 0, NOBODY, 60, true).holding(40);
    assert_eq!(turn.cached(), 40);
    ended(&limits, turn, (80, 50, 20), MINUTE);
    assert_eq!(spent(&limits[0]), [1.0, 100.0, 20.0, 30.0, 50.0, 80.0]);

    let _first = estimated(&limits, 60, 40, MINUTE);
    assert_eq!(spent(&limits[0]), [2.0, 160.0, 20.0, 50.0, 90.0, 140.0]);
    let taking = Charged::again(&limits, 0, NOBODY, 60, false).holding(40);
    ended(&limits, taking, (60, 50, 0), MINUTE);
    assert_eq!(spent(&limits[0]), [2.0, 160.0, 20.0, 50.0, 100.0, 140.0]);

    let retry = Charged::again(&limits, 0, NOBODY, 60, false);
    ended(&limits, retry, (60, 50, 0), MINUTE);
    assert_eq!(spent(&limits[0]), [2.0, 160.0, 20.0, 50.0, 150.0, 140.0]);
}

/// A word that ends untrued keeps its charge, and the part that its
/// decision charged as cached moves to the uncached budget: no count
/// confirmed the estimate. So the retry that follows, which is handed no
/// part, is charged no less than its worker read: where that worker holds
/// nothing of the prompt, the retry's end moves no budget, and the
/// uncached one holds the whole body. A word that takes alone gives the
/// cached budget nothing back. A word that holds no part moves nothing
/// and reads no clock, and an untrued end tells no token by kind.
#[test]
fn a_word_that_ends_untrued_moves_its_estimate_to_the_uncached_budget() {
    let limits = [by_kind(
        (None, Some(1_000)),
        [Some(300), Some(1_000), Some(500)],
    )];
    // The whole body estimated as cached: nothing as uncached.
    let first = estimated(&limits, 60, 60, MINUTE);
    assert_eq!(spent(&limits[0]), [1.0, 60.0, 0.0, 0.0, 60.0, 60.0]);
    untrued(&limits, first, || MINUTE);
    assert_eq!(spent(&limits[0]), [1.0, 60.0, 0.0, 60.0, 0.0, 60.0]);
    assert_eq!(limits[0].read().told, Some([0, 0, 0]), "no token is told");
    let retry = Charged::again(&limits, 0, NOBODY, 60, false);
    ended(&limits, retry, (60, 0, 0), MINUTE);
    assert_eq!(spent(&limits[0]), [1.0, 60.0, 0.0, 60.0, 0.0, 60.0]);

    let _first = estimated(&limits, 60, 40, MINUTE);
    assert_eq!(spent(&limits[0]), [2.0, 120.0, 0.0, 80.0, 40.0, 120.0]);
    let taking = Charged::again(&limits, 0, NOBODY, 60, false).holding(40);
    untrued(&limits, taking, || MINUTE);
    assert_eq!(spent(&limits[0]), [2.0, 120.0, 0.0, 120.0, 40.0, 120.0]);

    let passed = judge_marking(&limits, NOBODY, 60, MINUTE, |_| ()).expect("room");
    let whole = Charged::first(&limits, 0, passed, NOBODY, 60);
    untrued(&limits, whole, || panic!("no clock is read for no part"));
    assert_eq!(spent(&limits[0]), [3.0, 180.0, 0.0, 180.0, 40.0, 180.0]);
}

/// A limit takes an estimate where it states the budget of a part of the input,
/// and no other does. In one list with such a limit, a limit that states
/// no kind is charged its two amounts as ever, whatever the estimate, and
/// its end takes the one number it took.
#[test]
fn a_limit_with_no_input_kind_is_charged_as_it_was() {
    let plain = Limit::new(RateLimitBy::Admission, None, Some(1_000), 1.0).enforcing(true);
    let output = by_kind((None, None), [Some(300), None, None]);
    let uncached = by_kind((None, None), [None, Some(1_000), None]);
    let cached = by_kind((None, None), [None, None, Some(1_000)]);
    let takes = [&plain, &output, &uncached, &cached].map(Limit::takes_estimate);
    assert_eq!(takes, [false, false, true, true]);

    let limits = [plain, uncached];
    let word = estimated(&limits, 60, 40, MINUTE);
    assert_eq!(limits[0].spent(NOBODY), Some(60.0), "the body, whole");
    assert_eq!(spent(&limits[1]), [1.0, 60.0, 0.0, 20.0, 40.0, 60.0]);
    ended(&limits, word, (80, 50, 20), MINUTE);
    assert_eq!(limits[0].spent(NOBODY), Some(100.0));
    assert_eq!(spent(&limits[1]), [1.0, 100.0, 20.0, 30.0, 50.0, 80.0]);
}

/// A request that the look keeps out is judged as with no estimate, and a
/// count-only limit of its list then judges its parts of the input by the whole
/// body: it counts the request as one it would refuse under the uncached
/// budget, where the estimate's part would have fitted.
#[test]
fn a_count_only_limit_judges_a_request_the_look_kept_out_by_its_whole_body() {
    // One request a minute in `enforce`, and beside it a count-only limit of
    // fifty uncached tokens.
    let enforced = Limit::new(RateLimitBy::Admission, Some(1), None, 1.0).enforcing(true);
    let logged = by_kind((None, None), [None, Some(50), None]).enforcing(false);
    let limits = [enforced, logged];
    let _first = estimated(&limits, 60, 40, MINUTE);
    assert_eq!(spent(&limits[1]), [1.0, 60.0, 0.0, 20.0, 40.0, 60.0]);
    assert!(
        lacks_ahead(&limits, NOBODY, 60, MINUTE),
        "the second request"
    );
    assert_eq!(
        judge_marking(&limits, NOBODY, 60, MINUTE, |_| ()),
        Err(out_of(LimitAmount::Requests, 60))
    );
    assert_eq!(limits[1].read().would_refuse, [0, 0, 0, 1, 0, 0]);
    assert_eq!(
        spent(&limits[1]),
        [1.0, 60.0, 0.0, 20.0, 40.0, 60.0],
        "nothing taken"
    );
}
