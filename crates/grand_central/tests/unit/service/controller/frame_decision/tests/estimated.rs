//! The cases of a single request's frame under a document a binding of
//! which matches by a request's estimated uncached tokens
//! (`match.uncached_tokens`). No frame carries an estimate: a controller
//! takes it itself, at its decision. It is the frame's prompt less what
//! the deepest holder among its own list's workers holds of it, by the
//! controller's own index of cache events. The binding that the estimate
//! finds decides the request.

use smg_worker::kv_events::port::BatchOutcome;

use super::{held::ticket_of, *};
use crate::{
    service::controller::{
        decision_slots::tests::hearing_events, lifecycle::tests::a_released, Controller,
    },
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

/// A store, the holder of its worker objects, and the tables that its
/// index of cache events reads.
type Bed = (Arc<MemoryStore>, Arc<Objects<Members>>, Arc<KvTables>);

/// A document of three profiles and three bindings of one profile each. A
/// request that leaves 6,144 tokens or more to prefill goes by `cold`, one
/// that leaves 2,048 or more by `part`, and every other request by `warm`.
/// Where `held`, the binding of `part` names an admission that holds every
/// band under zero on a load limit of one send a worker. Its view reads
/// 512 block hashes of a request, a case's whole prompt. The document is
/// validated over the catalog that the standalone service serves under.
fn by_estimate(held: bool) -> AppliedSpec {
    estimating(held, "")
}

/// A routing key with a target source, as a binding states it behind its
/// profile: the three bindings of [`estimating`] name it alike.
const NUMBERED: &str = r#", "routing_key": { "sources": [
    { "header": "x-routing-key" }, { "header": "x-target", "target": true }] }"#;

/// [`by_estimate`] where each of the three bindings states `key` behind
/// its profile.
fn estimating(held: bool, key: &str) -> AppliedSpec {
    let (admissions, admission) = if held {
        let admissions = r#""admissions": { "batch": {
            "load_limits": { "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] },
            "scheduler": { "mode": "enforce", "retry_after_s": { "min": 1, "max": 2 },
              "queues": [{ "priority": { "max": -1 }, "size": 8, "timeout_ms": 1000 }] } } },"#;
        (admissions, r#", "admission": "batch""#)
    } else {
        ("", "")
    };
    let pick = r#"{ "pick": "random" }"#;
    let text = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "view": {{ "max_block_hashes": 512 }},
          "profiles": {{ "cold": {pick}, "part": {pick}, "warm": {pick} }},
          {admissions}
          "bindings": [
            {{ "match": {{ "model": "{BOOKED}", "uncached_tokens": {{ "min": 6144 }} }},
              "profile": "cold"{key} }},
            {{ "match": {{ "model": "{BOOKED}", "uncached_tokens": {{ "min": 2048 }} }},
              "profile": "part"{admission}{key} }},
            {{ "profile": "warm"{key} }}
          ]
        }}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a policy document");
    let served = Controller::served_catalog(StageRegistry::builtin());
    let served = served.stating_priorities().holding_requests();
    let applied = AppliedSpec::validate_in(&document, &served, &[]);
    applied.expect("a controller takes a single binding's match by the estimate")
}

/// A store under `document` with one worker that reports cache events
/// ([`hearing_events`]): the store's index says that the worker stored a
/// chain of [`HEAD`] blocks from the root.
fn holding_a_head(document: AppliedSpec) -> (Bed, WorkerId) {
    let head: Vec<u64> = (1..=HEAD).collect();
    let (store, objects, tables, worker) = hearing_events(document, BOOKED, &head);
    ((store, objects, tables), worker)
}

/// The block hashes of request `id`'s prompt of `blocks` blocks: the
/// stored chain's first, then blocks of its own.
fn chain_of(id: u8, blocks: u64) -> Vec<u64> {
    let own = 1_000 * u64::from(id);
    let held = blocks.min(HEAD);
    (1..=held).chain(own + 1..=own + blocks - held).collect()
}

/// The frame of request `id` in the band -100, from a host that holds
/// requests: a prompt of `blocks` blocks hashed by token
/// ([`chain_of`]). It states the size of a block, as a gateway's frame
/// does.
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

/// What `frame` is answered, as [`GATEWAY`]'s.
fn answered((store, objects, _): &Bed, frame: proto::DecideRequest) -> Decision {
    let now = Instant::now();
    served(store, objects, frame, GATEWAY, (now, now), None)
}

/// The profile that decides `frame`, as [`GATEWAY`]'s.
fn decided_under(bed: &Bed, frame: proto::DecideRequest) -> Option<u16> {
    let decision = answered(bed, frame);
    assert!(decision.pick().is_some(), "a pick: {decision:?}");
    decision.trace().made_under()
}

/// A frame is decided by the binding that its estimate finds. The
/// controller's index says that its one worker holds 256 blocks. A prompt
/// of 512 blocks whose first 256 are those leaves 4,096 tokens to prefill:
/// `part` takes it, where its whole size would name `cold`. One of 384
/// blocks leaves 2,048, the least `part` takes, and one of 383 leaves 16
/// fewer and goes by `warm`. A prompt that nobody holds counts whole: 384
/// blocks of it go by `cold`.
///
/// A frame that states no size of a block reads the document's, 16 tokens,
/// and is estimated as the frame that states it.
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
    // The document's block is the size of a frame that states none.
    let mut stateless = prompt_of(5, 512);
    let facts = stateless
        .facts
        .as_mut()
        .expect("the case's frame has facts");
    facts.block_size = 0;
    assert_eq!(decided_under(&bed, stateless), Some(PART), "by the view's");
}

/// A frame that names its worker takes no estimate: it is decided under
/// the binding that its whole prompt finds, where its gateway read the
/// number. Here each binding names one routing key with a target source,
/// and the controller's index says that its one worker holds 256 blocks. A
/// prompt of 512 blocks whose first 256 are those is estimated at 4,096
/// tokens and goes by `part`. The same prompt with a number counts whole,
/// at 8,192 tokens: `cold` decides it, on the worker the number counts. A
/// number past that worker sheds the request under the name of a named
/// worker: the number is read under such a document.
#[test]
fn a_frame_that_names_its_worker_is_decided_by_its_whole_prompt() {
    let (bed, _) = holding_a_head(estimating(false, NUMBERED));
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

/// The estimate counts a worker's second cache group by the size of a
/// main block, and a frame that states no size is counted by the
/// document's. The worker keeps a state group beside its main blocks: a
/// block of it spans four main blocks, and the one it retains ends on main
/// block 200. So the worker can serve 200 blocks of its 256 again, and a
/// prompt of 383 blocks leaves 2,928 tokens: `part` takes it, where the
/// main blocks alone would leave 2,032 and name `warm`. A prompt of 512
/// blocks goes by `part` too, with the size stated and with none.
///
/// Counted by a block of one token, that group's block would span 64 main
/// blocks. None that the group retains ends there, so the worker would
/// hold nothing, and the frame would go by `cold`.
#[test]
fn a_frame_of_no_stated_block_size_is_estimated_over_a_cache_group() {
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

/// A held request is decided at its ticket's turn by the binding that its
/// first estimate named. The binding of `part` holds requests on a load
/// limit of one send a worker. The first request takes that place. The
/// second, of the same estimate, is answered a ticket, which keeps the
/// blocks that its estimate found held. While it waits the worker's cache
/// events store its prompt whole: a new arrival with that prompt is
/// estimated at nothing and decided by `warm`, which holds none. Asked
/// again with its ticket, the second states its ticket's count: `part`
/// takes it again, and the ticket waits on. An estimate of its own would
/// name `warm` there, and place it past its admission. The first's lease
/// ends, and the same ask is answered a pick by `part`.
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
        issue(store, world, &taken, 1, &decision, booked)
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
