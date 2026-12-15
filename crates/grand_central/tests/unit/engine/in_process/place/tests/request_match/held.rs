//! A ticket keeps the first call's held-block count through its turn, even if the cache changes.
//! The turn uses its booking without a second admission count. Once spent, the ticket
//! has no stored count, so resubmitting it here takes a fresh estimate.

use super::*;
use crate::engine::framework::admission::AdmissionResult;

/// Only `part` can queue requests here, for negative priorities at a limit of one send per worker.
fn holding_part() -> (&'static InProcess, Arc<ChainIndex>) {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "profiles":{
          "cold":{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"},
          "part":{"filter":["healthy","not-tried"],"pick":"round-robin"},
          "warm":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "admissions":{"batch":{
          "load_limits":{"single":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
          "scheduler":{"mode":"enforce","retry_after_s":{"min":1,"max":2},
            "queues":[{"priority":-1,"size":1,"timeout_ms":1000}]}}},
        "bindings":[
          {"match":{"model":"*","uncached_tokens":{"min":1200}},"profile":"cold"},
          {"match":{"model":"*","uncached_tokens":{"min":512}},"profile":"part",
           "admission":"batch"},
          {"match":{"model":"*"},"profile":"warm"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let catalog = StageRegistry::builtin()
        .asking_by_placing_calls()
        .holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = InProcess::new(applied.expect("the document validates"));
    let index = Arc::new(ChainIndex::new());
    engine
        .affinity
        .set_indexes(Arc::new(Hands(Arc::clone(&index))));
    (hosted(engine), index)
}

fn counted(engine: &InProcess, result: AdmissionResult) -> u64 {
    let mut count = 0;
    engine.admission_counts(|row| {
        if row.admission == "batch" && row.band == Some(-100) && row.result == result {
            count = row.count;
        }
    });
    count
}

/// At the turn, zero held blocks would select `cold` and a fresh estimate would select `warm`.
#[tokio::test]
async fn a_held_request_is_placed_at_its_turn_by_the_binding_its_first_estimate_named() {
    let (engine, index) = holding_part();
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |tokens: &[u32], id: &'static str, ticket: Option<Ticket>| {
        let prompt = Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        };
        let request = PlaceRequest {
            prompt,
            request_id: Some(id),
            priority: -100,
            ticket,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        // The placement as its host keeps it, past the request's own text.
        engine.place(&request).map(Placement::kept)
    };
    let placed_by = |placed: &Placement<'_>, id: &str| {
        let record = engine.explained(id.as_bytes());
        (
            placed.profile,
            record.expect("the decision is kept").binding,
        )
    };
    let (part, warm) = (("part", Some(1)), ("warm", Some(2)));

    let others: [Vec<u32>; 2] = [(10_000..10_800).collect(), (20_000..20_800).collect()];
    let ids = ["fits-0", "fits-1"];
    let fits = |at: usize| place(&others[at], ids[at], None).expect("room");
    let fitted = [fits(0), fits(1)];
    assert_eq!(placed_by(&fitted[0], ids[0]), part);
    assert_eq!(placed_by(&fitted[1], ids[1]), part);

    // The 800 uncached tokens put the request in `part` while both slots are taken.
    let long: Vec<u32> = (0..1_600).collect();
    prompt_entry::stores(engine, &index, list[0].as_ref(), &long[..800]);
    let first = place(&long, "first", None).map(|placed| placed.profile);
    let Err(Unplaced::Held(ticket)) = first else {
        panic!("the load limit is full: {first:?}");
    };
    assert_eq!(counted(engine, AdmissionResult::Held), 1);

    prompt_entry::stores(engine, &index, list[0].as_ref(), &long);
    let arrival = place(&long, "arrival", None).expect("no admission holds it");
    assert_eq!(placed_by(&arrival, "arrival"), warm);
    drop(arrival);

    drop(fitted);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let passed = counted(engine, AdmissionResult::Passed);

    let turned = place(&long, "turn", Some(ticket)).expect("its turn came");
    assert_eq!(placed_by(&turned, "turn"), part);
    assert_eq!(
        counted(engine, AdmissionResult::Passed),
        passed,
        "a turn is the ticket's: it is not counted again"
    );
    drop(turned);

    let again = place(&long, "again", Some(ticket)).expect("a new arrival");
    assert_eq!(placed_by(&again, "again"), warm);
}
