//! The case of a match by a request's estimated uncached tokens beside
//! an admission that holds requests: a held request is placed at its
//! ticket's turn by the binding its first call's estimate named, whatever
//! the index of cache events learned while the ticket waited.

use super::*;
use crate::engine::framework::admission::AdmissionResult;

/// Requests of 1,200 estimated uncached tokens or more under `cold`, those
/// of 512 or more under `part`, and every other request under `warm`. The
/// admission `batch` of `part` holds every band under zero on a load limit of
/// one send a worker, and no admission holds a request of the other two.
/// Every decision is kept as a sample. The engine is one of a host that
/// asks by the placing calls, states each request's band and holds
/// requests, over an index of cache events that host hands.
fn holding_part() -> (&'static InProcess, Arc<ChainIndex>) {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "profiles":{
          "cold":{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"},
          "part":{"filter":["healthy","not-tried"],"pick":"round-robin"},
          "warm":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "admissions":{"batch":{
          "load_limits":{"single":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
          "scheduler":{"mode":"enforce","retry_after_s":{"min":1,"max":2},
            "queues":[{"priority":{"max":-1},"size":1,"timeout_ms":1000}]}}},
        "bindings":[
          {"match":{"model":"*","uncached_tokens":{"min":1200}},"profile":"cold"},
          {"match":{"model":"*","uncached_tokens":{"min":512}},"profile":"part",
           "admission":"batch"},
          {"match":{"model":"*"},"profile":"warm"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let catalog = StageRegistry::builtin()
        .asking_by_placing_calls()
        .stating_priorities()
        .holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = InProcess::new(applied.expect("the document validates"));
    let index = Arc::new(ChainIndex::new());
    engine
        .affinity
        .set_indexes(Arc::new(Hands(Arc::clone(&index))));
    (hosted(engine), index)
}

/// What `engine` counted of the admission `batch` in the band -100 under
/// the answer `result`.
fn counted(engine: &InProcess, result: AdmissionResult) -> u64 {
    let mut count = 0;
    engine.admission_counts(|row| {
        if row.admission == "batch" && row.band == Some(-100) && row.result == result {
            count = row.count;
        }
    });
    count
}

/// One held request, through its whole life. A worker holds the first
/// half of its prompt at its first call: its estimate is the other half,
/// `part` takes it, and `part`'s admission holds it on a ticket, since two
/// requests fill the load limit. The ticket keeps the blocks that the estimate
/// found held, as the hold step states them. While the ticket waits that
/// worker's cache events store the prompt whole: a new arrival with the
/// same prompt is estimated at nothing and placed by `warm`. Room opens
/// and the ticket's turn comes. Placed again with its ticket, the request
/// states the count its ticket keeps, so `part` takes it again, and it
/// passes on its turn's booking with no second count. A count of zero
/// would name `cold` there, and an estimate of its own `warm`. The ticket
/// then holds no count: handed back once more, it names no ticket on
/// file, and the request is estimated as the new arrival was.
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
    // The profile that placed the request `id`, and the binding its kept
    // decision names.
    let placed_by = |placed: &Placement<'_>, id: &str| {
        let record = engine.explained(id.as_bytes());
        (
            placed.profile,
            record.expect("the decision is kept").binding,
        )
    };
    let (part, warm) = (("part", Some(1)), ("warm", Some(2)));

    // Two requests of 800 tokens that no worker holds take the load limit's
    // room.
    let others: [Vec<u32>; 2] = [(10_000..10_800).collect(), (20_000..20_800).collect()];
    let ids = ["fits-0", "fits-1"];
    let fits = |at: usize| place(&others[at], ids[at], None).expect("room");
    let fitted = [fits(0), fits(1)];
    assert_eq!(placed_by(&fitted[0], ids[0]), part);
    assert_eq!(placed_by(&fitted[1], ids[1]), part);

    // The first call: a worker holds 800 of its 1,600 tokens, so it is
    // estimated at the other 800, taken by `part` and held.
    let long: Vec<u32> = (0..1_600).collect();
    prompt_entry::stores(engine, &index, list[0].as_ref(), &long[..800]);
    let first = place(&long, "first", None).map(|placed| placed.profile);
    let Err(Unplaced::Held(ticket)) = first else {
        panic!("the load limit is full: {first:?}");
    };
    assert_eq!(counted(engine, AdmissionResult::Held), 1);

    // The index moves while the ticket waits: the holder stores the rest.
    prompt_entry::stores(engine, &index, list[0].as_ref(), &long);
    let arrival = place(&long, "arrival", None).expect("no admission holds it");
    assert_eq!(placed_by(&arrival, "arrival"), warm);
    drop(arrival);

    // Room opens, and the ticket's turn comes.
    drop(fitted);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let passed = counted(engine, AdmissionResult::Passed);

    // The second decision: under the same binding, by the ticket's count.
    let turned = place(&long, "turn", Some(ticket)).expect("its turn came");
    assert_eq!(placed_by(&turned, "turn"), part);
    assert_eq!(
        counted(engine, AdmissionResult::Passed),
        passed,
        "a turn is the ticket's: it is not counted again"
    );
    drop(turned);

    // The ticket left the file, and its count with it.
    let again = place(&long, "again", Some(ticket)).expect("a new arrival");
    assert_eq!(placed_by(&again, "again"), warm);
}
