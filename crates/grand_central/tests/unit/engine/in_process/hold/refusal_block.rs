use std::cell::Cell;

use super::*;
use crate::engine::RefusalBlock;

fn answering(document: &PolicySpec) -> &'static InProcess {
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .answering_refusal_blocks();
    let applied = AppliedSpec::validate_in(document, &catalog, &[]);
    let applied = applied.expect("the document validates");
    Box::leak(Box::new(InProcess::new(applied)))
}

fn refusing(mut document: PolicySpec, refusal: Value) -> PolicySpec {
    let batch = document.admissions.get_mut("batch").expect("the admission");
    let scheduler = batch.scheduler.as_mut().expect("a scheduler");
    scheduler.refusal = serde_json::from_value(refusal).expect("a well-formed block");
    document
}

fn answer(block: &RefusalBlock) -> (u16, Vec<(&str, &str)>) {
    let named = block.headers().iter();
    let headers = named
        .map(|(name, text)| (name.as_str(), text.to_str().expect("a printable text")))
        .collect();
    (block.status().as_u16(), headers)
}

fn held_and_full(engine: &'static InProcess) -> [(Result<(), Unplaced>, Option<RefusalBlock>); 2] {
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let kept: [Cell<Option<RefusalBlock>>; 4] = Default::default();
    let lending = |cell: usize| PlaceRequest {
        refusal_block_kept: Some(&kept[cell]),
        ..request(-100, 0, None, WorkerLists::Single(members.lent()))
    };
    let fitted: Vec<_> = (0..2)
        .map(|cell| {
            let fits = lending(cell);
            let placed = engine.place(&fits).expect("room");
            assert_eq!(fits.refusal_block(), None, "a placed request reads none");
            placed
        })
        .collect();
    let answers = [2, 3].map(|cell| {
        let asked = lending(cell);
        let answered = engine.place(&asked).map(drop);
        (answered, asked.refusal_block())
    });
    let unlent = request(-100, 0, None, WorkerLists::Single(members.lent()));
    assert!(engine.place(&unlent).is_err());
    assert_eq!(unlent.refusal_block(), None, "no cell");
    drop(fitted);
    answers
}

#[test]
fn a_held_request_and_a_full_queues_refusal_read_the_schedulers_block() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let written = json!({ "status": 529, "headers": { "x-busy": "queue", "x-site": "east" } });
    let document = refusing(holding(stock("round_robin"), 1, load_limits, 1), written);
    let [(waits, of_held), (full, of_full)] = held_and_full(answering(&document));
    assert!(matches!(waits, Err(Unplaced::Held(_))), "{waits:?}");
    let block = of_held.expect("the scheduler's block");
    assert_eq!(
        answer(&block),
        (529, vec![("x-busy", "queue"), ("x-site", "east")])
    );
    let shed = |answer: &Result<(), Unplaced>| {
        matches!(
            answer,
            Err(Unplaced::Shed {
                reason: ShedReason::FlowLimit,
                emptied_by: ADMISSION,
                ..
            })
        )
    };
    assert!(shed(&full), "the admission holds one ticket: {full:?}");
    assert_eq!(of_full, Some(block), "one block for both");
}

#[test]
fn a_scheduler_with_no_block_answers_by_its_own_status() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 1));
    let [(waits, of_held), (full, of_full)] = held_and_full(engine);
    assert!(matches!(waits, Err(Unplaced::Held(_))), "{waits:?}");
    assert!(full.is_err());
    let block = of_held.expect("the place's own answer");
    assert_eq!(answer(&block), (429, Vec::new()));
    assert_eq!(of_full, Some(block));
}
