use std::{
    future::Future,
    pin::pin,
    task::{Context, Poll, Waker},
};

use super::*;
use crate::engine::framework::admission::AdmissionResult;

const ONE_QUEUE: &str = r#""queues":[{"priority":-1,"size":1,"timeout_ms":1000}]"#;

const PUTTING_OUT: &str = r#""size":2,"queues":[
    {"priority":-1,"size":2,"timeout_ms":1000,"can_preempt":true},
    {"priority":-11,"size":2,"timeout_ms":1000,"preemptible":"before_first_byte"}]"#;

fn holding_part() -> (&'static InProcess, Arc<ChainIndex>) {
    let index = Arc::new(ChainIndex::new());
    let engine = holding_part_over(Arc::new(Hands(Arc::clone(&index))), ONE_QUEUE);
    (engine, index)
}

fn holding_part_over(host: Arc<dyn CacheIndexes>, queues: &str) -> &'static InProcess {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "profiles":{
          "cold":{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"},
          "part":{"filter":["healthy","not-tried"],"pick":"round-robin"},
          "warm":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
        "admissions":{"batch":{
          "load_limits":{"single":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
          "scheduler":{"mode":"enforce","retry_after_s":{"min":1,"max":2},QUEUES}}},
        "bindings":[
          {"match":{"model":"*","uncached_tokens":{"min":1200}},"profile":"cold"},
          {"match":{"model":"*","uncached_tokens":{"min":512}},"profile":"part",
           "admission":"batch"},
          {"match":{"model":"*"},"profile":"warm"}]}"#;
    let text = text.replace("QUEUES", queues);
    let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
    let catalog = StageRegistry::builtin()
        .asking_by_placing_calls()
        .holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = InProcess::new(applied.expect("the document validates"));
    engine.affinity.set_indexes(host);
    hosted(engine)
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

type Under = (&'static str, Option<u32>);

const PART: Under = ("part", Some(1));

/// 800 of 1,600 tokens held (50 blocks of 16 -> `part`); at block size 64, 50 blocks select `warm`.
fn half_held(engine: &InProcess, index: &ChainIndex, holder: &dyn Worker) -> Vec<u32> {
    let long: Vec<u32> = (0..1_600).collect();
    prompt_entry::stores(engine, index, holder, &long[..800]);
    long
}

fn asked(
    engine: &'static InProcess,
    members: &PublishedList,
    (tokens, id): (&[u32], &'static str),
    priority: i32,
    ticket: Option<Ticket>,
) -> Result<Placement<'static>, Unplaced> {
    let prompt = Prompt {
        tokens: Some(tokens),
        ..Prompt::NONE
    };
    let request = PlaceRequest {
        prompt,
        request_id: Some(id),
        priority,
        ticket,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    engine.place(&request).map(Placement::kept)
}

fn decided_under(engine: &InProcess, placed: &Placement<'_>, id: &str) -> Under {
    let record = engine.explained(id.as_bytes());
    (
        placed.profile,
        record.expect("the decision is kept").binding,
    )
}

#[tokio::test]
async fn a_held_request_keeps_its_estimate_when_the_models_block_size_moves() {
    let index = Arc::new(ChainIndex::new());
    let host = Resized::of(&index, 16);
    let engine = holding_part_over(Arc::clone(&host) as Arc<dyn CacheIndexes>, ONE_QUEUE);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |tokens: &[u32], id, ticket| asked(engine, &members, (tokens, id), -100, ticket);

    let others: [Vec<u32>; 2] = [(10_000..10_800).collect(), (20_000..20_800).collect()];
    let fitted = [
        place(&others[0], "fits-0", None).expect("room"),
        place(&others[1], "fits-1", None).expect("room"),
    ];
    let long = half_held(engine, &index, list[0].as_ref());
    let first = place(&long, "first", None).map(|placed| placed.profile);
    let Err(Unplaced::Held(ticket)) = first else {
        panic!("the load limit is full: {first:?}");
    };

    host.learns(64);
    drop(fitted);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let turned = place(&long, "turn", Some(ticket)).expect("its turn came");
    assert_eq!(decided_under(engine, &turned, "turn"), PART);
}

#[tokio::test]
async fn a_put_back_keeps_its_requests_estimate_when_the_models_block_size_moves() {
    let index = Arc::new(ChainIndex::new());
    let host = Resized::of(&index, 16);
    let engine = holding_part_over(Arc::clone(&host) as Arc<dyn CacheIndexes>, PUTTING_OUT);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |tokens: &[u32], id, priority, ticket| {
        asked(engine, &members, (tokens, id), priority, ticket)
    };
    let others: [Vec<u32>; 2] = [(10_000..10_800).collect(), (20_000..20_800).collect()];
    let long = half_held(engine, &index, list[0].as_ref());

    let (out, wait) = engine.preemptible(|| place(&long, "out", -100, None));
    let (out, wait) = (out.expect("room"), wait.expect("listed"));
    assert_eq!(decided_under(engine, &out, "out"), PART);
    let stays = place(&others[0], "stays", -100, None).expect("room");
    let arrival = place(&others[1], "arrival", -5, None).map(|placed| placed.profile);
    let Err(Unplaced::Held(_)) = arrival else {
        panic!("the load limit is full: {arrival:?}");
    };
    let back = {
        let mut put_out = pin!(wait.preempted());
        let mut cx = Context::from_waker(Waker::noop());
        match put_out.as_mut().poll(&mut cx) {
            Poll::Ready(Unplaced::Held(back)) => back,
            other => panic!("put back ahead of its first byte: {other:?}"),
        }
    };

    host.learns(64);
    let turn = engine.turn(back);
    drop((out, wait, stays));
    engine.sweep(Instant::now());
    assert_eq!(turn.await, Turn::Now);
    let again = place(&long, "again", -100, Some(back)).expect("its turn came");
    assert_eq!(decided_under(engine, &again, "again"), PART);
}
