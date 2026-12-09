//! The cases of a rate limit's `refusal` block at the engine over worker
//! lists: the placing call writes the block of the limit that refused in
//! the cell its request lends ([`PlaceRequest::refusal_block_kept`]), and
//! the request's host reads it beside the call's refusal
//! ([`PlaceRequest::refusal_block`]).

use http::StatusCode;

use super::*;
use crate::{
    document::spec::TenantSpec,
    engine::{decision::LimitAmount, RefusalBlock},
};

/// The engine of `document` under a host that states each request's
/// tenant and its band, and answers by a written block.
fn answering(document: &PolicySpec) -> &'static InProcess {
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .stating_priorities()
        .answering_refusal_blocks();
    let applied = AppliedSpec::validate_in(document, &catalog, &[]);
    hosted_as(applied.expect("the document validates"))
}

/// The status of `block`, as a number.
fn status(block: &RefusalBlock) -> u16 {
    block.status().as_u16()
}

/// The headers of `block`, each a name and its text.
fn headers(block: &RefusalBlock) -> Vec<(&str, &str)> {
    let named = block.headers().iter();
    named
        .map(|(name, text)| (name.as_str(), text.to_str().expect("a printable text")))
        .collect()
}

/// A request that a limit refuses reads the block of the limit whose
/// amount had no room: the status and the headers that limit writes, and
/// the place's own status, 429 with no header, under a limit that writes
/// none. A request that is placed reads no block, and neither does a
/// request that lends no cell.
#[test]
fn a_refused_request_reads_the_block_of_the_limit_that_refused() {
    // Four tokens a tenant under a written block, and two requests a
    // minute a tenant under none. The tenant `gold` has the tokens of many
    // requests, so its requests run out first.
    let written = json!({ "status": 529, "headers": { "x-busy": "tokens", "x-site": "east" } });
    let plenty = json!({ "gold": { "tokens_per_minute": 400 } });
    let limits = json!([
        { "tokens_per_minute": 4, "refusal": written, "tenants": plenty },
        { "requests_per_minute": 2 },
    ]);
    let mut document = limiting(stock("round_robin"), 1, limits);
    document
        .tenants
        .insert("gold".to_owned(), TenantSpec::default());
    let engine = answering(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let bare = |tenant: &'static str| asked(Some(tenant), 0, WorkerLists::Single(members.lent()));
    let kept: [Cell<Option<RefusalBlock>>; 3] = Default::default();
    let request = |tenant: &'static str, cell: usize| PlaceRequest {
        refusal_block_kept: Some(&kept[cell]),
        ..bare(tenant)
    };
    let placed = request("a", 0);
    assert_eq!(placed.refusal_block(), None, "a request as it is made");
    drop(engine.place(&placed).expect("a placement"));
    assert_eq!(placed.refusal_block(), None, "no limit refused it");
    // The tenant's four tokens are spent: the tokens' limit refuses.
    let over = request("a", 1);
    assert!(engine.place(&over).is_err());
    let block = over.refusal_block().expect("the limit's block");
    assert_eq!(status(&block), 529);
    assert_eq!(headers(&block), [("x-busy", "tokens"), ("x-site", "east")]);
    assert_eq!(block.status(), StatusCode::from_u16(529).expect("a status"));
    assert_eq!(over.refusal_block(), Some(block), "read twice, one block");
    // The tenant `gold` has tokens for a third request and no third
    // request: the limit that writes no block refuses it.
    drop(engine.place(&bare("gold")).expect("a placement"));
    drop(engine.place(&bare("gold")).expect("a placement"));
    let third = request("gold", 2);
    assert!(engine.place(&third).is_err());
    let own = third.refusal_block().expect("the place's own answer");
    assert_eq!((status(&own), headers(&own)), (429, Vec::new()));
    // A request that lends no cell is refused alike and reads none.
    let unlent = bare("gold");
    assert!(engine.place(&unlent).is_err());
    assert_eq!(unlent.refusal_block(), None, "no cell");
}

/// An amount that a tenant's entry under a limit writes is the limit's
/// too. The limit states requests alone, and its entry gives the tenant
/// `gold` four tokens: a request of that tenant over its tokens reads the
/// limit's block, by the amount that the entry states.
#[test]
fn a_tenant_refused_by_its_entrys_amount_reads_its_limits_block() {
    let scarce = json!({ "gold": { "tokens_per_minute": 4 } });
    let limits = json!([
        { "requests_per_minute": 600, "refusal": { "status": 529 }, "tenants": scarce },
    ]);
    let mut document = limiting(stock("round_robin"), 1, limits);
    document
        .tenants
        .insert("gold".to_owned(), TenantSpec::default());
    let engine = answering(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let kept = Cell::new(None);
    let amount = Cell::new(None);
    let request = || PlaceRequest {
        refusal_block_kept: Some(&kept),
        refusal_amount_kept: Some(&amount),
        ..asked(Some("gold"), 0, WorkerLists::Single(members.lent()))
    };
    drop(engine.place(&request()).expect("a placement"));
    let second = request();
    assert!(engine.place(&second).is_err());
    assert_eq!(second.refusal_amount(), Some(LimitAmount::Tokens));
    let block = second.refusal_block().expect("the limit's block");
    assert_eq!(status(&block), 529);
}

/// A document that writes no block answers a limit's refusal by the
/// place's own status under any host: the block is the one made where
/// the document was applied, and two refusals read the same one.
#[test]
fn a_document_with_no_block_answers_a_limits_refusal_by_its_own_status() {
    let limits = json!([{ "requests_per_minute": 1 }]);
    let engine = hosted(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let kept: [Cell<Option<RefusalBlock>>; 2] = Default::default();
    let request = |cell: usize| PlaceRequest {
        refusal_block_kept: Some(&kept[cell]),
        ..asked(None, 0, WorkerLists::Single(members.lent()))
    };
    drop(engine.place(&request(0)).expect("a placement"));
    let (second, third) = (request(0), request(1));
    assert!(engine.place(&second).is_err());
    assert!(engine.place(&third).is_err());
    let block = second.refusal_block().expect("the place's own answer");
    assert_eq!((status(&block), headers(&block)), (429, Vec::new()));
    assert_eq!(third.refusal_block(), Some(block));
}

/// A refusal that no block answers writes nothing in the request's cell,
/// and clears nothing there, as the cell of a refusal's amount is left. A
/// limit refuses a tenant's request, which reads the limit's block. A call
/// of another tenant over a list of no worker is refused by no place of
/// the spec. It reads no block in a cell that holds none, and the cell
/// that the earlier call wrote in keeps that block: a host lends each
/// call a cell that holds none.
#[test]
fn a_refusal_that_no_block_answers_leaves_the_cell_as_it_was_lent() {
    let written = json!({ "status": 529 });
    let limits = json!([{ "requests_per_minute": 1, "refusal": written }]);
    let engine = answering(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let nobody = PublishedList::new(pool(0));
    let kept: [Cell<Option<RefusalBlock>>; 2] = Default::default();
    let lending = |tenant: &'static str, cell: usize, lists| PlaceRequest {
        refusal_block_kept: Some(&kept[cell]),
        ..asked(Some(tenant), 0, lists)
    };
    let first = lending("a", 0, WorkerLists::Single(members.lent()));
    drop(engine.place(&first).expect("a placement"));
    let refused = lending("a", 0, WorkerLists::Single(members.lent()));
    assert!(engine.place(&refused).is_err());
    let block = refused.refusal_block().expect("the limit's block");
    assert_eq!(status(&block), 529);
    let unplaced = lending("b", 1, WorkerLists::Single(nobody.lent()));
    assert!(engine.place(&unplaced).is_err());
    assert_eq!(unplaced.refusal_block(), None, "no block answers it");
    let again = lending("b", 0, WorkerLists::Single(nobody.lent()));
    assert!(engine.place(&again).is_err());
    assert_eq!(
        again.refusal_block(),
        Some(block),
        "the cell is not cleared"
    );
}

/// A pair's request that a limit refuses ahead of its two sides reads the
/// limit's block as a single request does.
#[test]
fn a_refused_pair_reads_the_block_of_the_limit_that_refused() {
    // Three tokens a tenant: less than the cases' body.
    let written = json!({ "status": 529, "headers": { "x-busy": "tokens" } });
    let limits = json!([{ "tokens_per_minute": 3, "refusal": written }]);
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = answering(&limiting(presets, 1, limits));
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
        refusal_block_kept: Some(&kept),
        ..asked(Some("a"), 0, WorkerLists::Pair(lists))
    };
    assert!(engine.place(&request).is_err());
    let block = request.refusal_block().expect("the limit's block");
    assert_eq!(
        (status(&block), headers(&block)),
        (529, vec![("x-busy", "tokens")])
    );
}
