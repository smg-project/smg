use super::*;

fn sizes() -> Vec<(&'static str, Side, u32)> {
    SIZES.with_borrow_mut(std::mem::take)
}

fn sizes_by_side<D: Decides<M>, M: RequestMaker>(
    door: &D,
    gateway: GatewayId,
    first: &M,
    again: Option<&M>,
    released: bool,
) -> [Vec<(&'static str, u32)>; 2] {
    SIZES.with_borrow_mut(Vec::clear);
    let now = Instant::now();
    let mut guard = DecisionGuard::decide_under(door, gateway, first, now).expect("a decision");
    guard.dispatched(now);
    if let Some(again) = again {
        let picked = guard.decide_decode_under(again, now);
        assert!(picked.is_ok_and(|decision| decision.pick().is_some()));
    }
    if released {
        guard.released_decode(ReleaseReason::ClientGone, now);
    } else {
        let decode = target_at(guard.decision(), 0).pair.expect("a pair");
        guard.dispatched_decode(now);
        guard.completed(&outcome(Side::Decode, decode.decode_id), now);
    }
    drop(guard);
    let heard = sizes();
    let of = |side: Side| {
        let words = heard.iter().filter(|word| word.1 == side);
        words.map(|&(word, _, size)| (word, size)).collect()
    };
    [of(Side::Prefill), of(Side::Decode)]
}

#[test]
fn a_decode_calls_side_states_the_calls_size_at_every_word() {
    let host = Host::of(1, 2);
    let classes = every(1, 2);
    let first = host.asks(&classes, true);
    let stated = first.0.facts.prompt_tokens;
    let mut again = host.asks(&classes, true);
    again.0.facts.prompt_tokens = stated + 7;
    let (door, local, called) = (&host.engine, GatewayId::LOCAL, stated + 7);
    let own = [
        ("issued", stated),
        ("dispatched", stated),
        ("completed", stated),
    ];
    let [prefill, decode] = sizes_by_side(door, local, &first, Some(&again), false);
    assert_eq!(prefill, own);
    assert_eq!(
        decode,
        [
            ("issued", called),
            ("dispatched", called),
            ("completed", called),
        ]
    );
    let [_, decode] = sizes_by_side(door, local, &first, Some(&again), true);
    assert_eq!(decode, [("issued", called), ("released", called)]);
    let [_, decode] = sizes_by_side(door, local, &first, None, false);
    assert_eq!(decode, own);
    let with = host.asks(&classes, false);
    let [_, decode] = sizes_by_side(door, local, &with, None, false);
    assert_eq!(decode, own);
}

#[test]
fn a_decode_calls_side_states_the_calls_text_lengths_at_every_word() {
    let host = Host::of(1, 2);
    let classes = every(1, 2);
    let of_text = |chars, bytes| {
        let mut asks = host.asks(&classes, true);
        let facts = &mut asks.0.facts;
        (facts.prompt_tokens, facts.prompt_chars, facts.prompt_bytes) = (0, chars, bytes);
        asks
    };
    let (first, again) = (of_text(400, 800), of_text(900, 1_800));
    let (door, local) = (&host.engine, GatewayId::LOCAL);
    let heard = |again, released| {
        LENGTHS.with_borrow_mut(Vec::clear);
        let _ = sizes_by_side(door, local, &first, again, released);
        let heard = LENGTHS.with_borrow_mut(std::mem::take);
        let of = |side| {
            let words = heard.iter().filter(|word| word.0 == side);
            words.map(|word| word.1).collect::<Vec<_>>()
        };
        [of(Side::Prefill), of(Side::Decode)]
    };
    let (own, called) = ([400, 800, 200], [900, 1_800, 450]);
    let [prefill, decode] = heard(Some(&again), false);
    assert_eq!(prefill, [own; 3], "issued, sent and ended");
    assert_eq!(decode, [called; 3], "issued, sent and ended");
    let [_, decode] = heard(Some(&again), true);
    assert_eq!(decode, [called; 2], "issued and released");
    let [_, decode] = heard(None, false);
    assert_eq!(decode, [own; 3], "with no call");
}
