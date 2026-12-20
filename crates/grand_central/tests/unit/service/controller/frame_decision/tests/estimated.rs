//! A single request's frame carries no estimate. At decision time, `match.uncached_tokens`
//! uses the prompt length less the longest prefix the cache-event index reports for any
//! worker on the request's list. Naming a worker on the plain ring bypasses estimation.
//! A zero block size selects the view's default of 16 tokens here.

use smg_worker::kv_events::port::BatchOutcome;

use super::{held::ticket_of, *};
use crate::{
    service::controller::{
        decision_slots::tests::{hearing_events, taken_under, written_ready},
        lifecycle::tests::a_released,
        workers::worker_objects::WorkerObjects,
        Controller,
    },
    store::{Signals, WorkerFacts},
    worker_host::{
        tests::{stored_chain, stored_state_group},
        KvTables,
    },
};

/// The places of the cases' profiles, in their names' order.
const COLD: u16 = 0;
const PART: u16 = 1;
const WARM: u16 = 2;

/// The tokens of one block of a case's prompt.
const BLOCK: u32 = 16;

/// The blocks that the cases' one worker holds, from the root.
const HEAD: u64 = 256;

type Bed = (Arc<MemoryStore>, Arc<Objects<Members>>, Arc<KvTables>);

/// With `held`, only `part` queues negative priorities, at a limit of one send per worker.
/// The view can read all 512 block hashes of the longest test prompt.
fn by_estimate(held: bool) -> AppliedSpec {
    estimating(held, "", r#"{ "pick": "random" }"#)
}

const NUMBERED: &str = r#", "routing_key": { "sources": [
    { "header": "x-routing-key" }, { "header": "x-target", "target": true }] }"#;

fn estimating(held: bool, key: &str, profile: &str) -> AppliedSpec {
    let (admissions, admission) = if held {
        let admissions = r#""admissions": { "batch": {
            "load_limits": { "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] },
            "scheduler": { "mode": "enforce", "retry_after_s": { "min": 1, "max": 2 },
              "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }] } } },"#;
        (admissions, r#", "admission": "batch""#)
    } else {
        ("", "")
    };
    let text = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "view": {{ "max_block_hashes": 512{key} }},
          "profiles": {{ "cold": {profile}, "part": {profile}, "warm": {profile} }},
          {admissions}
          "bindings": [
            {{ "match": {{ "model": "{BOOKED}", "uncached_tokens": {{ "min": 6144 }} }},
              "profile": "cold" }},
            {{ "match": {{ "model": "{BOOKED}", "uncached_tokens": {{ "min": 2048 }} }},
              "profile": "part"{admission} }},
            {{ "profile": "warm" }}
          ]
        }}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a policy document");
    let served = Controller::served_catalog(StageRegistry::builtin());
    let served = served.holding_requests();
    let applied = AppliedSpec::validate_in(&document, &served, &[]);
    applied.expect("a controller takes a single binding's match by the estimate")
}

fn holding_a_head(document: AppliedSpec) -> (Bed, WorkerId) {
    let head: Vec<u64> = (1..=HEAD).collect();
    let (store, objects, tables, worker) = hearing_events(document, BOOKED, &head);
    ((store, objects, tables), worker)
}

/// Prompt hashes share the stored prefix up to `HEAD` blocks, then diverge by request ID.
fn chain_of(id: u8, blocks: u64) -> Vec<u64> {
    let own = 1_000 * u64::from(id);
    let held = blocks.min(HEAD);
    (1..=held).chain(own + 1..=own + blocks - held).collect()
}

fn prompt_of(id: u8, blocks: u64) -> proto::DecideRequest {
    let mut frame = frame_for(BOOKED, id, u64::from(id));
    frame.holds_requests = true;
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    facts.priority = -100;
    facts.block_hashes = chain_of(id, blocks);
    facts.hash_kind = proto::HashKind::Token.into();
    facts.block_size = BLOCK;
    facts.prompt_tokens = u32::try_from(blocks).expect("a few blocks") * BLOCK;
    frame
}

fn answered((store, objects, _): &Bed, frame: proto::DecideRequest) -> Decision {
    let now = Instant::now();
    served(store, objects, frame, GATEWAY, (now, now), None)
}

fn decided_under(bed: &Bed, frame: proto::DecideRequest) -> Option<u16> {
    let decision = answered(bed, frame);
    assert!(decision.pick().is_some(), "a pick: {decision:?}");
    decision.trace().made_under()
}

/// With 256 of 384 blocks cached, exactly 2,048 tokens remain, the lower bound of `part`.
#[test]
fn a_frame_is_decided_by_the_binding_its_estimate_finds() {
    let (bed, _) = holding_a_head(by_estimate(false));
    assert_eq!(decided_under(&bed, prompt_of(1, 512)), Some(PART), "half");
    assert_eq!(decided_under(&bed, prompt_of(2, 384)), Some(PART), "least");
    assert_eq!(decided_under(&bed, prompt_of(3, 383)), Some(WARM), "less");
    // No block of this one is the worker's: it counts whole.
    let mut unheld = prompt_of(4, 384);
    let facts = unheld.facts.as_mut().expect("the case's frame has facts");
    facts.block_hashes = (5_000..5_384).collect();
    assert_eq!(decided_under(&bed, unheld), Some(COLD), "whole");
    let mut stateless = prompt_of(5, 512);
    let facts = stateless
        .facts
        .as_mut()
        .expect("the case's frame has facts");
    facts.block_size = 0;
    assert_eq!(decided_under(&bed, stateless), Some(PART), "by the view's");
}

#[test]
fn a_frame_that_names_its_worker_is_decided_by_its_whole_prompt() {
    let ring = r#"{ "score": ["consistent-hash"], "pick": "best" }"#;
    let (bed, _) = holding_a_head(estimating(false, NUMBERED, ring));
    let naming = |id: u8, number: u32| {
        let mut frame = prompt_of(id, 512);
        frame.named_worker = Some(number);
        frame
    };
    assert_eq!(
        decided_under(&bed, prompt_of(1, 512)),
        Some(PART),
        "estimated"
    );
    assert_eq!(decided_under(&bed, naming(2, 0)), Some(COLD), "whole");
    let past = answered(&bed, naming(3, 7));
    let missed = Some((ShedReason::NoEndpoints, "target-worker"));
    assert_eq!(shed_of(&past), missed, "{past:?}");
}

/// The retained state block caps reuse at 200 main blocks, leaving 2,928 tokens of a
/// 383-block prompt. Counting all 256 main blocks would leave 2,032 and select `warm`.
#[test]
fn a_frame_of_no_stated_block_size_is_estimated_over_a_cache_group() {
    // A state block spans four 16-token main blocks. Assuming one token per main block
    // puts boundaries 64 blocks apart, missing block 200 and routing 512 blocks to `cold`.
    let (bed, worker) = holding_a_head(by_estimate(false));
    let head: Vec<u64> = (1..=HEAD).collect();
    let grouped = stored_state_group(&bed.2, worker, 2, (1, &head), 4 * BLOCK, &[200]);
    assert_eq!(grouped, BatchOutcome::Applied);
    assert_eq!(decided_under(&bed, prompt_of(1, 383)), Some(PART), "capped");
    assert_eq!(decided_under(&bed, prompt_of(2, 512)), Some(PART), "stated");
    let mut stateless = prompt_of(3, 512);
    let facts = stateless
        .facts
        .as_mut()
        .expect("the case's frame has facts");
    facts.block_size = 0;
    assert_eq!(decided_under(&bed, stateless), Some(PART), "by the view's");
}

/// The ticket keeps its first cached block count. A fresh estimate here would bypass admission.
#[test]
fn a_held_frame_finds_at_its_turn_the_binding_of_its_first_estimate() {
    let (bed, worker) = holding_a_head(by_estimate(true));
    let (store, objects, tables) = &bed;
    let hand = open(store, GATEWAY);
    let now = Instant::now();
    let first = Checked::new(prompt_of(1, 512)).expect("a frame the record holds");
    let taken = taken_at(&first, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let filed = store.deciding(|world| {
        let decided = decide(store, world, objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        assert_eq!(decision.trace().made_under(), Some(PART), "the first");
        issue(store, world, objects, &taken, 1, &decision, booked)
    });
    let first = filed.expect("the store files the lease").expect("a pick");

    let held = |ticket: Option<u64>| {
        let mut frame = prompt_of(2, 512);
        frame.ticket = ticket;
        answered(&bed, frame)
    };
    let ticket = ticket_of(&held(None));
    // The index moves while the ticket waits: the worker stores the rest.
    let whole = chain_of(2, 512);
    assert_eq!(
        stored_chain(tables, worker, 2, &whole),
        BatchOutcome::Applied
    );
    let mut arrival = prompt_of(3, 512);
    let facts = arrival.facts.as_mut().expect("the case's frame has facts");
    facts.block_hashes = whole;
    assert_eq!(decided_under(&bed, arrival), Some(WARM), "held whole now");
    assert_eq!(
        ticket_of(&held(Some(ticket))),
        ticket,
        "by its first estimate"
    );

    lifecycle::released(store, &hand, &a_released(first.id.0)).expect("the frame reads");
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    let turned = held(Some(ticket));
    assert!(turned.pick().is_some(), "its turn came: {turned:?}");
    assert_eq!(turned.trace().made_under(), Some(PART), "by `part` again");
}

/// [`holding_a_head`] with the one worker in `role`, the list a frame of that side is decided over.
fn holding_a_head_as(document: AppliedSpec, role: Role) -> Bed {
    let head: Vec<u64> = (1..=HEAD).collect();
    let store = Arc::new(MemoryStore::new());
    let workers = WorkerObjects::new(Arc::clone(&store));
    store.lend_cache_indexes(workers.cache_indexes());
    let (objects, tables) = (workers.holder(), workers.kv_tables());
    store.apply(document).expect("above the unbound start");
    let key = "http://events:8000".to_owned();
    let facts = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        role,
        wire_modes: WireModes::HTTP,
        models: vec![BOOKED.to_owned()],
        dp_size: 1,
        signals: Signals {
            events: true,
            ..Signals::default()
        },
        ..WorkerFacts::default()
    };
    let worker = written_ready(&store, &objects, facts);
    let stored = stored_chain(&tables, worker, 1, &head);
    assert_eq!(stored, BatchOutcome::Applied);
    store.set_term(1);
    (store, objects, tables)
}

/// What a controller answers a frame that hands its ticket back cut in blocks of 64 tokens, where
/// the frame that took the ticket was cut in blocks of 16. The frames are of `phase`, over one
/// worker in `role` that holds 256 blocks of 16 tokens of the 8,192-token prompt. The ticket's turn
/// has not come. With `retaken`, a take of the lead between the two frames drops the ticket.
fn handed_back_in_wider_blocks(role: Role, phase: proto::Phase, retaken: bool) -> String {
    let (store, objects, _) = &holding_a_head_as(by_estimate(true), role);
    let of_phase = |id: u8| {
        let mut frame = prompt_of(id, 512);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.phase = phase.into();
        frame
    };
    let asked = |frame: proto::DecideRequest, leased: bool, term: u64| {
        let request = Checked::new(frame).expect("a frame the record holds");
        let taken = taken_under(&request, GATEWAY, term, Instant::now());
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        store.deciding(|world| {
            let decided = if phase == proto::Phase::Single {
                decide(store, world, objects, &taken, &mut frames, &loads, &own)
            } else {
                decide_alone(store, world, objects, &taken, &mut frames, &loads, &own)
            };
            let (decision, booked) = decided.expect("the engine decides");
            if leased {
                let filed = issue(store, world, objects, &taken, term, &decision, booked);
                filed.expect("the store files the lease").expect("a pick");
            }
            decision
        })
    };
    // The first request takes the worker's one send under `part`; the second waits behind it.
    let first = asked(of_phase(1), true, 1);
    let under = first.trace().made_under();
    let mut held = of_phase(2);
    let waits = asked(held.clone(), false, 1);
    let Decision::Queue(queue) = &waits else {
        return format!("no ticket behind a first made under {under:?}: {waits:?}");
    };
    let ticket = queue.ticket;
    let term = if retaken { 3 } else { 1 };
    if retaken {
        store.set_term(term);
        store.with_snapshot(|world| world.front().lead_taken(term << LeaseId::MINTED_UNDER));
    }
    held.ticket = Some(ticket);
    let facts = held.facts.as_mut().expect("the case's frame has facts");
    facts.block_size = 4 * BLOCK;
    facts.block_hashes = (9_001..=9_128).collect();
    match asked(held, false, term) {
        Decision::Queue(queue) if queue.ticket == ticket => "waits on its ticket".to_owned(),
        other => {
            let picked = other.pick().is_some();
            let under = other.trace().made_under();
            format!("left its ticket: picked {picked}, made under {under:?}")
        }
    }
}

/// The ticket's first estimate is 4,096 uncached tokens, which `part` takes and holds. Read in the
/// wider blocks its 256 blocks would be more than the prompt: an estimate of zero, which `warm`
/// takes with no admission. So for a single frame, and for a prefill frame decided alone.
#[test]
fn a_ticket_handed_back_in_another_block_size_keeps_its_binding() {
    let single = handed_back_in_wider_blocks(Role::Single, proto::Phase::Single, false);
    let prefill = handed_back_in_wider_blocks(Role::Prefill, proto::Phase::Prefill, false);
    let waits = "waits on its ticket";
    assert_eq!([single.as_str(), prefill.as_str()], [waits, waits]);
}

/// The replica keeps a dropped ticket's estimate with what its request paid: the request asked
/// again in wider blocks is filed under `part` again.
#[test]
fn a_dropped_tickets_request_asked_again_in_another_block_size_keeps_its_binding() {
    let dropped = handed_back_in_wider_blocks(Role::Single, proto::Phase::Single, true);
    assert_eq!(dropped, "waits on its ticket");
}
