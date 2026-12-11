//! The cases of the amount a limit's refusal names, at the engine over
//! worker lists: the placing call writes it in the cell its request lends
//! ([`PlaceRequest::refusal_amount_kept`]), and the request's host reads it
//! beside the call's typed refusal ([`PlaceRequest::refusal_amount`]).

use super::*;
use crate::engine::{decision::LimitAmount, Refusal};

/// The engine's typed word of a placing call that placed nobody.
fn refusal_of(engine: &'static InProcess, request: &PlaceRequest<'_>) -> Option<Refusal> {
    let unplaced = engine.place(request).map(drop).expect_err("no placement");
    unplaced.refusal()
}

/// A request that a limit refuses reads the amount that had no room for
/// it, beside the call's typed refusal: the tokens where the requests
/// have room, the requests where they have none, and the first of the two
/// where several limits refuse. A request that is placed reads none.
#[test]
fn a_refused_request_reads_the_first_amount_with_no_room() {
    // Two requests a minute for the admission, and four tokens a tenant:
    // one request of the cases' body.
    let limits = json!([
        { "by": "tenant", "tokens_per_minute": 4, "mode": "enforce" },
        { "by": "admission", "requests_per_minute": 2, "mode": "enforce" },
    ]);
    let engine = hosted(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let bare = |tenant: &'static str| asked(Some(tenant), 0, WorkerLists::Single(members.lent()));
    // A cell a request: nothing clears one.
    let kept: [Cell<Option<LimitAmount>>; 4] = Default::default();
    let request = |tenant: &'static str, cell: usize| PlaceRequest {
        refusal_amount_kept: Some(&kept[cell]),
        ..bare(tenant)
    };
    let placed = request("a", 0);
    assert_eq!(placed.refusal_amount(), None, "a request as it is made");
    drop(engine.place(&placed).expect("a placement"));
    assert_eq!(placed.refusal_amount(), None, "no limit refused it");
    // The tenant's four tokens are spent, and the admission has a request
    // left.
    let over = request("a", 1);
    let refusal = refusal_of(engine, &over);
    assert!(
        matches!(refusal, Some(Refusal::Limit { .. })),
        "{refusal:?}"
    );
    assert_eq!(over.refusal_amount(), Some(LimitAmount::Tokens));
    // Another tenant takes the admission's second request. A third
    // tenant's request then lacks a request alone, and the first tenant's
    // lacks both: the requests stand first in a refusal's order, though
    // their limit stands second in the list.
    drop(engine.place(&bare("b")).expect("a placement"));
    let third = request("c", 2);
    assert!(refusal_of(engine, &third).is_some());
    assert_eq!(third.refusal_amount(), Some(LimitAmount::Requests));
    let both = request("a", 3);
    assert!(refusal_of(engine, &both).is_some());
    assert_eq!(both.refusal_amount(), Some(LimitAmount::Requests));
    assert_eq!(
        limits_of(engine),
        [([2, 2, 0, 0, 0], 2), ([2, 2, 0, 0, 0], 1)],
        "each limit counts the requests it had no room for"
    );
}

/// A document that states no limit of tokens charges by the step that
/// keeps no word of the charge, and that step writes the amount as the
/// other does. A limit that does not enforce refuses nothing: its request
/// is placed and reads no amount, though the limit had no room. A request
/// that lends no cell is judged alike and reads no amount.
#[test]
fn a_limit_of_requests_alone_names_its_requests_and_a_counted_one_names_nothing() {
    for (mode, refuses) in [("enforce", true), ("count-only", false)] {
        let limits = json!([{ "by": "admission", "requests_per_minute": 1, "mode": mode }]);
        let engine = hosted(&limiting(stock("round_robin"), 1, limits));
        let list = pool(2);
        let members = PublishedList::new(Arc::clone(&list));
        let kept = Cell::new(None);
        let request = || PlaceRequest {
            refusal_amount_kept: Some(&kept),
            ..asked(None, 0, WorkerLists::Single(members.lent()))
        };
        drop(engine.place(&request()).expect("a placement"));
        let second = request();
        let placed = engine.place(&second).map(drop);
        assert_eq!(placed.is_err(), refuses, "{mode}");
        let named = refuses.then_some(LimitAmount::Requests);
        assert_eq!(second.refusal_amount(), named, "{mode}");
        let unlent = asked(None, 0, WorkerLists::Single(members.lent()));
        assert_eq!(engine.place(&unlent).map(drop).is_err(), refuses, "{mode}");
        assert_eq!(unlent.refusal_amount(), None, "{mode}: no cell");
    }
}

/// What the engine answers a pair's request under `limits`, ahead of its
/// two sides: its typed refusal and the amount the request reads.
fn pair_refused(limits: Value) -> (Option<Refusal>, Option<LimitAmount>) {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&limiting(presets, 1, limits));
    let prefills = side("prefill", WorkerType::Prefill, 2);
    let decodes = side("decode", WorkerType::Decode, 2);
    let published = [&prefills, &decodes].map(|list| PublishedList::new(Arc::clone(list)));
    let classes = PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]);
    let lists = PairLists {
        prefill: published[0].lent(),
        decode: published[1].lent(),
        classes: &classes,
        admission: &Open,
        prefill_places: None,
        decode_places: None,
        prefill_stalled: &[],
        prefill_held: &[],
        decode_stalled: &[],
        decode_held: &[],
    };
    let kept = Cell::new(None);
    let request = PlaceRequest {
        refusal_amount_kept: Some(&kept),
        ..asked(Some("a"), 0, WorkerLists::Pair(lists))
    };
    (refusal_of(engine, &request), request.refusal_amount())
}

/// A pair's request that a limit refuses ahead of its two sides reads its
/// amount as a single request does: of all its tokens, and of its input.
#[test]
fn a_refused_pair_reads_the_amount_that_had_no_room() {
    // Three tokens a tenant, of each amount: less than the cases' body.
    for (amount, named) in [
        ("tokens_per_minute", LimitAmount::Tokens),
        ("input_tokens_per_minute", LimitAmount::InputTokens),
    ] {
        let limits = json!([{ "by": "tenant", amount: 3, "mode": "enforce" }]);
        let refused = Some(Refusal::Limit { retry_after: None });
        assert_eq!(pair_refused(limits), (refused, Some(named)), "{amount}");
    }
}
