//! For a local rate-limit refusal, the host can read the limit's block alongside the refusal
//! via [`PlaceRequest::refusal_block`]. Lend an empty [`PlaceRequest::refusal_block_kept`]
//! cell per call. A refusal with no answering block leaves the cell untouched, as with the
//! amount cell.

use http::StatusCode;

use super::*;
use crate::engine::RefusalBlock;

fn answering(document: &PolicySpec) -> &'static InProcess {
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .answering_refusal_blocks();
    let applied = AppliedSpec::validate_in(document, &catalog, &[]);
    hosted_as(applied.expect("the document validates"))
}

fn status(block: &RefusalBlock) -> u16 {
    block.status().as_u16()
}

fn headers(block: &RefusalBlock) -> Vec<(&str, &str)> {
    let named = block.headers().iter();
    named
        .map(|(name, text)| (name.as_str(), text.to_str().expect("a printable text")))
        .collect()
}

#[test]
fn a_refused_request_reads_the_block_of_the_limit_that_refused() {
    let written = json!({ "status": 529, "headers": { "x-busy": "tokens", "x-site": "east" } });
    let limits = json!([
        { "by": "tenant", "tokens_per_minute": 4, "mode": "enforce", "refusal": written },
        { "by": "admission", "requests_per_minute": 2, "mode": "enforce" },
    ]);
    let engine = answering(&limiting(stock("round_robin"), 1, limits));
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
    let over = request("a", 1);
    assert!(engine.place(&over).is_err());
    let block = over.refusal_block().expect("the limit's block");
    assert_eq!(status(&block), 529);
    assert_eq!(headers(&block), [("x-busy", "tokens"), ("x-site", "east")]);
    assert_eq!(block.status(), StatusCode::from_u16(529).expect("a status"));
    assert_eq!(over.refusal_block(), Some(block), "read twice, one block");
    // A fresh tenant isolates the admission limit, which has no custom block.
    drop(engine.place(&bare("b")).expect("a placement"));
    let third = request("c", 2);
    assert!(engine.place(&third).is_err());
    let own = third.refusal_block().expect("the place's own answer");
    assert_eq!((status(&own), headers(&own)), (429, Vec::new()));
    let unlent = bare("c");
    assert!(engine.place(&unlent).is_err());
    assert_eq!(unlent.refusal_block(), None, "no cell");
}

/// A `count-only` limit cannot supply the block even if it comes first with the same budget.
#[test]
fn a_counted_limits_block_answers_no_refusal() {
    let limits = json!([
        { "by": "admission", "requests_per_minute": 1, "refusal": { "status": 418 } },
        { "by": "admission", "requests_per_minute": 1, "mode": "enforce", "refusal": { "status": 529 } },
    ]);
    let engine = answering(&limiting(stock("round_robin"), 1, limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let kept = Cell::new(None);
    let request = || PlaceRequest {
        refusal_block_kept: Some(&kept),
        ..asked(None, 0, WorkerLists::Single(members.lent()))
    };
    drop(engine.place(&request()).expect("a placement"));
    let second = request();
    assert!(engine.place(&second).is_err());
    let block = second.refusal_block().expect("the enforcing limit's block");
    assert_eq!(status(&block), 529);
}

/// For a limit with no custom block, the spec supplies a shared 429 with no headers at apply
/// time, even on a host without custom block support.
#[test]
fn a_document_with_no_block_answers_a_limits_refusal_by_its_own_status() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 1, "mode": "enforce" }]);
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

/// An empty list can prevent placement without triggering a refusal block.
#[test]
fn a_refusal_that_no_block_answers_leaves_the_cell_as_it_was_lent() {
    let written = json!({ "status": 529 });
    let limits = json!([
        { "by": "tenant", "requests_per_minute": 1, "mode": "enforce", "refusal": written },
    ]);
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

#[test]
fn a_refused_pair_reads_the_block_of_the_limit_that_refused() {
    let written = json!({ "status": 529, "headers": { "x-busy": "tokens" } });
    let limits = json!([
        { "by": "tenant", "tokens_per_minute": 3, "mode": "enforce", "refusal": written },
    ]);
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
