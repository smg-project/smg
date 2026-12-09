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
    // Two requests a minute and four tokens:
    // one request of the cases' body.
    let limits = json!([
        { "tokens_per_minute": 4 },
        { "requests_per_minute": 2 },
    ]);
    let engine = hosted(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let bare = |body_tokens| PlaceRequest {
        body_tokens,
        ..asked(None, 0, WorkerLists::Single(members.lent()))
    };
    // A cell a request: nothing clears one.
    let kept: [Cell<Option<LimitAmount>>; 4] = Default::default();
    let request = |body_tokens, cell: usize| PlaceRequest {
        refusal_amount_kept: Some(&kept[cell]),
        ..bare(body_tokens)
    };
    let placed = request(4, 0);
    assert_eq!(placed.refusal_amount(), None, "a request as it is made");
    drop(engine.place(&placed).expect("a placement"));
    assert_eq!(placed.refusal_amount(), None, "no limit refused it");
    // The four tokens are spent. One request remains.
    let over = request(4, 1);
    let refusal = refusal_of(engine, &over);
    assert!(
        matches!(refusal, Some(Refusal::Limit { .. })),
        "{refusal:?}"
    );
    assert_eq!(over.refusal_amount(), Some(LimitAmount::Tokens));
    // A request of no tokens takes the last request. The next such
    // request lacks a request alone. A body of four lacks both amounts.
    drop(engine.place(&bare(0)).expect("a placement"));
    let third = request(0, 2);
    assert!(refusal_of(engine, &third).is_some());
    assert_eq!(third.refusal_amount(), Some(LimitAmount::Requests));
    let both = request(4, 3);
    assert!(refusal_of(engine, &both).is_some());
    assert_eq!(both.refusal_amount(), Some(LimitAmount::Requests));
    assert_eq!(
        limits_of(engine),
        [([2, 2, 0], 0), ([2, 2, 0], 0)],
        "each limit counts the requests it had no room for"
    );
}

/// A limit of requests alone names its amount in the cell the host
/// lends. A request with no cell reads no amount.
#[test]
fn a_limit_of_requests_alone_names_its_amount_in_a_lent_cell() {
    let limits = json!([{ "requests_per_minute": 1 }]);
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
    assert!(placed.is_err());
    assert_eq!(second.refusal_amount(), Some(LimitAmount::Requests));
    let unlent = asked(None, 0, WorkerLists::Single(members.lent()));
    assert!(engine.place(&unlent).is_err());
    assert_eq!(unlent.refusal_amount(), None, "no cell");
}

/// A pair's request that a limit refuses ahead of its two sides reads its
/// amount as a single request does.
#[test]
fn a_refused_pair_reads_the_amount_that_had_no_room() {
    // Three tokens a tenant: less than the cases' body.
    let limits = json!([{ "tokens_per_minute": 3 }]);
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
    let refusal = refusal_of(engine, &request);
    assert_eq!(refusal, Some(Refusal::Limit { retry_after: None }));
    assert_eq!(request.refusal_amount(), Some(LimitAmount::Tokens));
}
