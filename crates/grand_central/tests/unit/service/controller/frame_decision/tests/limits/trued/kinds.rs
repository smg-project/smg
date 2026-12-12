//! The cases of a limit that states a kind of token under a served
//! controller. A frame is charged its whole body as uncached where its
//! controller decides it, a single request's, a pair's and an encode
//! request's, and its refusal names the kind with no room. The good end
//! that states the request's tokens corrects each kind's budget by the
//! three counts of its `Completed` frame: the end of a single's lease, and
//! the end of a pair's decode, which is an encode request's too. The
//! controller's page shows the tokens by kind. The cases of a host that
//! decides in its own process stand with the engine's
//! (tests/unit/engine/in_process/admitted/limits/kinds.rs).

use super::{
    encode_request::{asked_encode, encode_asking, encode_bed, filed_encode},
    pair::{asked_pair, pair_asking, pair_bed, side_ended, side_sent},
    *,
};

/// One limit by admission in `enforce` that states three kinds: a
/// hundred uncached tokens a minute, a thousand cached, thirty of output.
fn by_kind() -> Value {
    json!([{
        "by": "admission",
        "uncached_tokens_per_minute": 100,
        "cached_tokens_per_minute": 1000,
        "output_tokens_per_minute": 30,
        "mode": "enforce"
    }])
}

/// A good end of `lease` that states `tokens_in` tokens of its prompt,
/// `tokens_cached` of them from a cache, and `tokens_out` of its answer.
fn good_of(lease: &Lease, tokens_in: u32, tokens_cached: u32, tokens_out: u32) -> proto::Completed {
    proto::Completed {
        tokens_cached,
        ..good(lease, tokens_in, tokens_out)
    }
}

/// The series of the tokens that a limit's good ends told, by kind.
const TOKENS: &str = "smg_policy_admission_rate_limit_tokens_total";

/// The page of the controller at `store`, which must tell each of these
/// rows once of the first limit of the admission `batch`: `passed`
/// requests, the requests `refused` under each kind's amount, and the
/// tokens `told` of each kind. The kinds stand in the order uncached,
/// cached, output.
#[track_caller]
fn told_once(store: &MemoryStore, passed: u64, refused: [u64; 3], told: [u64; 3]) -> String {
    let page = series_of(store);
    let requests = "smg_policy_admission_rate_limit_requests_total";
    let of = r#"admission="batch",rate_limit="0""#;
    let mut rows = vec![format!(r#"{requests}{{{of},result="passed"}} {passed}"#)];
    for (at, kind) in ["uncached", "cached", "output"].into_iter().enumerate() {
        let (refused, told) = (refused[at], told[at]);
        rows.push(format!(
            r#"{requests}{{{of},result="refused",amount="{kind}_tokens"}} {refused}"#
        ));
        rows.push(format!(r#"{TOKENS}{{{of},kind="{kind}"}} {told}"#));
    }
    for row in rows {
        let times = page.lines().filter(|line| **line == row).count();
        assert_eq!(times, 1, "{row}: {page}");
    }
    page
}

/// A frame's body is charged to the uncached budget whole where its
/// controller decides it, and a body that the budget has no room for is
/// refused under that amount. The first lease's good end states that most
/// of its prompt came from a cache: the uncached budget gets that part
/// back, and the same body is decided. A long answer then takes the
/// output's budget into debt, and the next frame is refused under that
/// amount. An end that states no cached part leaves its input uncached,
/// whole. The controller's page tells the two ends' tokens by kind, and
/// each refusal under its kind.
#[test]
fn a_limit_by_kind_charges_corrects_and_names_its_kinds_at_a_controller() {
    let bed = bed(&by_kind());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let first = leased(&bed, asking(1, 60), GATEWAY);
    // Forty uncached tokens are left: a second body of sixty has none.
    let over = filed(&bed, asking(2, 60), GATEWAY).0;
    assert_eq!(lacking(&over), Some(LimitAmount::UncachedTokens));
    // Fifty-five of the first prompt's sixty tokens were cached.
    say_sent(store, &hand, &first);
    say_ended(store, &hand, &good_of(&first, 60, 55, 5));
    let second = leased(&bed, asking(3, 60), GATEWAY);
    // An answer of a hundred tokens: over seventy of debt, on thirty a
    // minute. This end states no cached part.
    say_sent(store, &hand, &second);
    say_ended(store, &hand, &good_of(&second, 60, 0, 100));
    let after = filed(&bed, asking(4, 1), GATEWAY).0;
    assert_eq!(lacking(&after), Some(LimitAmount::OutputTokens));
    assert_eq!(kept(store), 0, "each end took the word of its charge");

    let page = told_once(store, 2, [1, 0, 1], [65, 55, 105]);
    assert!(
        page.contains(&format!("# TYPE {TOKENS} counter\n")),
        "{page}"
    );
}

#[test]
fn a_controller_corrects_the_input_charge_by_the_completed_prompt_alone() {
    let limits = json!([{
        "by": "admission", "input_tokens_per_minute": 100, "mode": "enforce"
    }]);
    for (prompt, cached, output, seconds) in [(40, 30, 500, 12), (80, 70, 5, 36), (0, 0, 50, 24)] {
        let bed = bed(&limits);
        let store = &bed.0;
        store.with_snapshot(|world| {
            let admission = world.spec().engine().admitted().expect("batch");
            admission.limits_of(0)[0].freeze_refill();
        });
        let hand = open(store, GATEWAY);
        let first = leased(&bed, asking(1, 60), GATEWAY);
        say_sent(store, &hand, &first);
        say_ended(store, &hand, &good_of(&first, prompt, cached, output));
        let (next, lease) = filed(&bed, asking(2, 80), GATEWAY);
        assert!(lease.is_none());
        assert_eq!(lacking(&next), Some(LimitAmount::InputTokens));
        assert_eq!(limited(&next), Some(seconds), "prompt {prompt}");
        assert_eq!(kept(store), 0);
    }
}

/// Says a good end of the decode of the pair's `lease` through `hand`,
/// from the worker `served`: it states `counts`, the tokens of its prompt,
/// those of them that came from a cache, and the tokens of its answer.
fn decode_ended(
    store: &MemoryStore,
    hand: &Hand,
    lease: &Lease,
    served: WorkerId,
    (tokens_in, tokens_cached, tokens_out): (u32, u32, u32),
) {
    let frame = proto::Completed {
        side: proto::Side::Decode.into(),
        class: Class::Ok.into(),
        tokens_in,
        tokens_cached,
        tokens_out,
        ..a_completed(lease.id.0, served)
    };
    say_ended(store, hand, &frame);
}

/// A pair's body is charged to the uncached budget whole where its
/// controller decides it, as a single request's is, and a body that the
/// budget has no room for is refused under that amount. The prefill's end
/// corrects no kind, whatever it states: the same body is refused still.
/// The good end of the first pair's decode states that most of its prompt
/// came from a cache: the uncached budget gets that part back, and the
/// same body is decided. A long answer then takes the output's budget into
/// debt, and the next pair is refused under that amount. The controller's
/// page tells the two decodes' tokens by kind and none of the prefill's
/// end, and each refusal under its kind.
#[test]
fn a_pairs_limit_by_kind_charges_at_its_ask_and_corrects_at_its_decodes_end() {
    let bed = pair_bed(&by_kind());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    // The `n`th pair, of sixty tokens, decided and filed, and both its
    // sides said sent: its prefill side's lease and its decode's worker.
    let out = |n: u8| {
        let (decision, sides) = asked_pair(&bed, pair_asking(n, 60, false));
        let (prefill, decode) = sides.unwrap_or_else(|| panic!("no pick: {decision:?}"));
        side_sent(store, &hand, &prefill, proto::Side::Prefill);
        side_sent(store, &hand, &prefill, proto::Side::Decode);
        (prefill, decode)
    };
    // The amount that refuses the `n`th pair, of `size` tokens.
    let lacks = |n: u8, size: u32| lacking(&asked_pair(&bed, pair_asking(n, size, false)).0);
    let (first, decode) = out(1);
    // Forty uncached tokens are left: a second body of sixty has none.
    assert_eq!(lacks(2, 60), Some(LimitAmount::UncachedTokens));
    let ended = (&first, proto::Side::Prefill);
    side_ended(store, &hand, ended, first.booked, (60, 0));
    assert_eq!(lacks(3, 60), Some(LimitAmount::UncachedTokens));
    // Fifty-five of the first prompt's sixty tokens were cached.
    decode_ended(store, &hand, &first, decode, (60, 55, 5));
    let (second, decode) = out(4);
    // An answer of a hundred tokens: over seventy of debt, on thirty a
    // minute. This end states no cached part.
    decode_ended(store, &hand, &second, decode, (60, 0, 100));
    assert_eq!(lacks(5, 1), Some(LimitAmount::OutputTokens));
    assert_eq!(kept(store), 0, "each decode's end took its pair's word");
    // Two pairs passed. Two were refused under the uncached amount and
    // one under the output's.
    told_once(store, 2, [2, 0, 1], [65, 55, 105]);
}

/// An encode request's body is charged to the uncached budget whole where
/// its controller decides it, as a pair's is, and a body that the budget
/// has no room for is refused under that amount. The prefill's end
/// corrects no kind, whatever it states: the same body is refused still.
/// The good end of the first request's decode states that most of its
/// prompt came from a cache: the uncached budget gets that part back, and
/// the same body is decided. A long answer then takes the output's budget
/// into debt, and the next request is refused under that amount. The
/// controller's page tells the two decodes' tokens by kind and none of the
/// prefill's end, and each refusal under its kind.
#[test]
fn an_encode_requests_limit_by_kind_charges_at_its_ask_and_corrects_at_its_decodes_end() {
    let bed = encode_bed(&by_kind());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    // The `n`th encode request, of one item and sixty tokens, decided and
    // filed, and both its sides said sent: its prefill side's lease and
    // its decode's worker.
    let out = |n: u8| {
        let (prefill, decode) = filed_encode(&bed, encode_asking(n, 1, 60, false));
        let decode = decode.expect("issued with its prefill").booked;
        side_sent(store, &hand, &prefill, proto::Side::Prefill);
        side_sent(store, &hand, &prefill, proto::Side::Decode);
        (prefill, decode)
    };
    // The amount that refuses the `n`th encode request, of `size` tokens.
    let lacks = |n: u8, size: u32| {
        let (decision, filed) = asked_encode(&bed, encode_asking(n, 1, size, false), 1, &|| ());
        assert!(matches!(filed, Ok(None)), "a refusal files no lease");
        lacking(&decision)
    };
    let (first, decode) = out(1);
    // Forty uncached tokens are left: a second body of sixty has none.
    assert_eq!(lacks(2, 60), Some(LimitAmount::UncachedTokens));
    let ended = (&first, proto::Side::Prefill);
    side_ended(store, &hand, ended, first.booked, (60, 0));
    assert_eq!(lacks(3, 60), Some(LimitAmount::UncachedTokens));
    // Fifty-five of the first prompt's sixty tokens were cached.
    decode_ended(store, &hand, &first, decode, (60, 55, 5));
    let (second, decode) = out(4);
    // An answer of a hundred tokens: over seventy of debt, on thirty a
    // minute. This end states no cached part.
    decode_ended(store, &hand, &second, decode, (60, 0, 100));
    assert_eq!(lacks(5, 1), Some(LimitAmount::OutputTokens));
    assert_eq!(kept(store), 0, "each decode's end took its request's word");
    // Two requests passed. Two were refused under the uncached amount and
    // one under the output's.
    told_once(store, 2, [2, 0, 1], [65, 55, 105]);
}

/// The catalog a controller serves takes a kind's budget in an admission
/// of single requests, in one that a binding of the plan `pd-pair` names
/// and in one that a binding of the plan `epd` names. The good end of a
/// pair's decode corrects each kind there, and an encode request's end is
/// its pair's.
#[test]
fn a_controllers_catalog_takes_a_budget_by_kind_under_each_plan() {
    for pair in [false, true] {
        let taken = judged(&limiting(pair, 1, 1.0, &by_kind()));
        assert!(taken.is_ok(), "of pairs, {pair}: {:?}", taken.err());
    }
    let taken = judged(&encoding(1, &by_kind()));
    assert!(taken.is_ok(), "of encode requests: {:?}", taken.err());
}
