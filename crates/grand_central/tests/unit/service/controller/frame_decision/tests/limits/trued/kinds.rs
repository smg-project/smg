//! Without a cache estimate, the whole body starts as uncached. A successful completion splits
//! the reported prompt between uncached and cached budgets. With no cached count it stays wholly
//! uncached. Output debt can block the next request. Refusals name the exhausted kind.
//! For pairs and encode requests only the decode's counts adjust these budgets and contribute
//! to the token metrics, whatever the prefill reports.

use super::{
    encode_request::{asked_encode, encode_asking, encode_bed, filed_encode},
    pair::{asked_pair, pair_asking, pair_bed, side_ended, side_sent},
    *,
};

fn by_kind() -> Value {
    json!([{
        "by": "admission",
        "uncached_tokens_per_minute": 100,
        "cached_tokens_per_minute": 1000,
        "output_tokens_per_minute": 30,
        "mode": "enforce"
    }])
}

/// `tokens_cached` is part of `tokens_in`.
fn good_of(lease: &Lease, tokens_in: u32, tokens_cached: u32, tokens_out: u32) -> proto::Completed {
    proto::Completed {
        tokens_cached,
        ..good(lease, tokens_in, tokens_out)
    }
}

const TOKENS: &str = "smg_policy_admission_rate_limit_tokens_total";

/// Both arrays use uncached, cached, output order. Each expected metrics row must occur once.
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

#[test]
fn a_limit_by_kind_charges_corrects_and_names_its_kinds_at_a_controller() {
    let bed = bed(&by_kind());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let first = leased(&bed, asking(1, 60), GATEWAY);
    let over = filed(&bed, asking(2, 60), GATEWAY).0;
    assert_eq!(lacking(&over), Some(LimitAmount::UncachedTokens));
    say_sent(store, &hand, &first);
    say_ended(store, &hand, &good_of(&first, 60, 55, 5));
    let second = leased(&bed, asking(3, 60), GATEWAY);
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

#[test]
fn a_pairs_limit_by_kind_charges_at_its_ask_and_corrects_at_its_decodes_end() {
    let bed = pair_bed(&by_kind());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let out = |n: u8| {
        let (decision, sides) = asked_pair(&bed, pair_asking(n, 60, false));
        let (prefill, decode) = sides.unwrap_or_else(|| panic!("no pick: {decision:?}"));
        side_sent(store, &hand, &prefill, proto::Side::Prefill);
        side_sent(store, &hand, &prefill, proto::Side::Decode);
        (prefill, decode)
    };
    let lacks = |n: u8, size: u32| lacking(&asked_pair(&bed, pair_asking(n, size, false)).0);
    let (first, decode) = out(1);
    assert_eq!(lacks(2, 60), Some(LimitAmount::UncachedTokens));
    let ended = (&first, proto::Side::Prefill);
    side_ended(store, &hand, ended, first.booked, (60, 0));
    assert_eq!(lacks(3, 60), Some(LimitAmount::UncachedTokens));
    decode_ended(store, &hand, &first, decode, (60, 55, 5));
    let (second, decode) = out(4);
    decode_ended(store, &hand, &second, decode, (60, 0, 100));
    assert_eq!(lacks(5, 1), Some(LimitAmount::OutputTokens));
    assert_eq!(kept(store), 0, "each decode's end took its pair's word");
    told_once(store, 2, [2, 0, 1], [65, 55, 105]);
}

#[test]
fn an_encode_requests_limit_by_kind_charges_at_its_ask_and_corrects_at_its_decodes_end() {
    let bed = encode_bed(&by_kind());
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let out = |n: u8| {
        let (prefill, decode) = filed_encode(&bed, encode_asking(n, 1, 60, false));
        let decode = decode.expect("issued with its prefill").booked;
        side_sent(store, &hand, &prefill, proto::Side::Prefill);
        side_sent(store, &hand, &prefill, proto::Side::Decode);
        (prefill, decode)
    };
    let lacks = |n: u8, size: u32| {
        let (decision, filed) = asked_encode(&bed, encode_asking(n, 1, size, false), 1, &|| ());
        assert!(matches!(filed, Ok(None)), "a refusal files no lease");
        lacking(&decision)
    };
    let (first, decode) = out(1);
    assert_eq!(lacks(2, 60), Some(LimitAmount::UncachedTokens));
    let ended = (&first, proto::Side::Prefill);
    side_ended(store, &hand, ended, first.booked, (60, 0));
    assert_eq!(lacks(3, 60), Some(LimitAmount::UncachedTokens));
    decode_ended(store, &hand, &first, decode, (60, 55, 5));
    let (second, decode) = out(4);
    decode_ended(store, &hand, &second, decode, (60, 0, 100));
    assert_eq!(lacks(5, 1), Some(LimitAmount::OutputTokens));
    assert_eq!(kept(store), 0, "each decode's end took its request's word");
    told_once(store, 2, [2, 0, 1], [65, 55, 105]);
}

#[test]
fn a_controllers_catalog_takes_a_budget_by_kind_under_each_plan() {
    for pair in [false, true] {
        let taken = judged(&limiting(pair, 1, 1.0, &by_kind()));
        assert!(taken.is_ok(), "of pairs, {pair}: {:?}", taken.err());
    }
    let taken = judged(&encoding(1, &by_kind()));
    assert!(taken.is_ok(), "of encode requests: {:?}", taken.err());
}
