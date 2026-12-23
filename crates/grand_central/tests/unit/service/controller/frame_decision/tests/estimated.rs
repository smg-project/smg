use smg_worker::kv_events::port::BatchOutcome;

use super::{held::ticket_of, *};
use crate::{
    service::controller::{
        decision_slots::tests::{hearing_events, taken_under, written_ready},
        frame_decision::decide_encode,
        lifecycle::tests::a_released,
        workers::worker_objects::WorkerObjects,
        Controller,
    },
    store::{EncodeHandoff, EncodeOffer, Signals, WorkerFacts},
    worker_host::{
        tests::{stored_chain, stored_state_group},
        KvTables,
    },
};

const COLD: u16 = 0;
const PART: u16 = 1;
const WARM: u16 = 2;

const BLOCK: u32 = 16;

const HEAD: u64 = 256;

type Bed = (Arc<MemoryStore>, Arc<Objects<Members>>, Arc<KvTables>);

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

#[test]
fn a_frame_is_decided_by_the_binding_its_estimate_finds() {
    let (bed, _) = holding_a_head(by_estimate(false));
    assert_eq!(decided_under(&bed, prompt_of(1, 512)), Some(PART), "half");
    assert_eq!(decided_under(&bed, prompt_of(2, 384)), Some(PART), "least");
    assert_eq!(decided_under(&bed, prompt_of(3, 383)), Some(WARM), "less");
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

/// Hands back a ticket taken in 16-token blocks at size 64; `retaken` drops it via a lead take.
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

#[test]
fn a_ticket_handed_back_in_another_block_size_keeps_its_binding() {
    let single = handed_back_in_wider_blocks(Role::Single, proto::Phase::Single, false);
    let prefill = handed_back_in_wider_blocks(Role::Prefill, proto::Phase::Prefill, false);
    let waits = "waits on its ticket";
    assert_eq!([single.as_str(), prefill.as_str()], [waits, waits]);
}

#[test]
fn a_dropped_tickets_request_asked_again_in_another_block_size_keeps_its_binding() {
    let dropped = handed_back_in_wider_blocks(Role::Single, proto::Phase::Single, true);
    assert_eq!(dropped, "waits on its ticket");
}

const P_COLD: u16 = 0;
const P_DPART: u16 = 2;
const P_PART: u16 = 5;
const P_WARM: u16 = 6;

fn pair_estimating(plan: &str, held: bool, key: &str, prefill: &str) -> AppliedSpec {
    let (admissions, admission) = if held {
        let admissions = r#""admissions": { "batch": {
            "load_limits": { "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] },
            "scheduler": { "mode": "enforce", "retry_after_s": { "min": 1, "max": 2 },
              "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }] } } },"#;
        (admissions, r#", "admission": "batch""#)
    } else {
        ("", "")
    };
    let encode = if plan == "epd" {
        r#", "encode": "enc""#
    } else {
        ""
    };
    let text = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "plans": {{ "pd-pair": {{ "decode": "after-prefill" }} }},
          "view": {{ "max_block_hashes": 512{key} }},
          "profiles": {{
            "cold": {prefill}, "part": {prefill}, "warm": {prefill},
            "dcold": {{ "pick": "random" }}, "dpart": {{ "pick": "random" }},
            "dwarm": {{ "pick": "random" }}, "enc": {{ "pick": "random" }}
          }},
          {admissions}
          "bindings": [
            {{ "match": {{ "model": "{BOOKED}", "uncached_tokens": {{ "min": 6144 }} }},
              "plan": "{plan}", "profile": {{ "prefill": "cold", "decode": "dcold"{encode} }} }},
            {{ "match": {{ "model": "{BOOKED}", "uncached_tokens": {{ "min": 2048 }} }},
              "plan": "{plan}", "profile": {{ "prefill": "part", "decode": "dpart"{encode} }}{admission} }},
            {{ "match": {{ "model": "{BOOKED}" }},
              "plan": "{plan}", "profile": {{ "prefill": "warm", "decode": "dwarm"{encode} }} }}
          ]
        }}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a policy document");
    let served = Controller::served_catalog(StageRegistry::builtin()).holding_requests();
    AppliedSpec::validate_in(&document, &served, &[])
        .expect("a controller takes a pair binding's match by the estimate")
}

fn pair_bed_with_head(document: AppliedSpec, encode: bool) -> (Bed, WorkerId, WorkerId) {
    let head: Vec<u64> = (1..=HEAD).collect();
    let store = Arc::new(MemoryStore::new());
    let workers = WorkerObjects::new(Arc::clone(&store));
    store.lend_cache_indexes(workers.cache_indexes());
    let (objects, tables) = (workers.holder(), workers.kv_tables());
    store.apply(document).expect("above the unbound start");
    let add = |name: &str, role: Role| {
        let key = format!("http://{name}:8000");
        let handoff = match role {
            Role::Encode | Role::Prefill if encode => EncodeOffer {
                handoff: EncodeHandoff::Push,
                producer: role == Role::Encode,
                consumer: role == Role::Prefill,
                connector: Some("a".to_owned()),
                references: false,
                contract: None,
            },
            _ => EncodeOffer::default(),
        };
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            engine_kind: "one".to_owned(),
            incarnation: 1,
            role,
            wire_modes: WireModes::HTTP,
            models: vec![BOOKED.to_owned()],
            dp_size: 1,
            max_running: Some(4),
            encode: handoff,
            signals: Signals {
                events: true,
                ..Signals::default()
            },
            ..WorkerFacts::default()
        };
        written_ready(&store, &objects, facts)
    };
    let prefill = add("p0", Role::Prefill);
    let decode = add("d0", Role::Decode);
    if encode {
        add("e0", Role::Encode);
    }
    assert_eq!(
        stored_chain(&tables, prefill, 1, &head),
        BatchOutcome::Applied
    );
    store.set_term(1);
    ((store, objects, tables), prefill, decode)
}

fn pair_prompt(id: u8, blocks: u64, later: bool, items: bool) -> proto::DecideRequest {
    let mut frame = prompt_of(id, blocks);
    frame.decode_later = later;
    let facts = frame.facts.as_mut().expect("the frame has facts");
    facts.phase = if items {
        proto::Phase::Encode.into()
    } else {
        proto::Phase::Prefill.into()
    };
    if items {
        frame.encode = Some(proto::EncodeItems {
            keys: vec![proto::Identity {
                form: Some(proto::identity::Form::Plain("item-a".to_owned())),
            }],
            one: None,
            references: false,
            decode_images: false,
        });
    }
    frame
}

fn pair_decided((store, objects, _): &Bed, frame: proto::DecideRequest, encode: bool) -> Decision {
    let request = Checked::new(frame).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let decided = store.deciding(|world| {
        if encode {
            decide_encode(store, world, objects, &taken, &mut frames, &loads, &own)
        } else {
            decide_pair(store, world, objects, &taken, &mut frames, &loads, &own)
        }
    });
    decided.expect("the engine decides").0
}

fn pair_filed(
    (store, objects, _): &Bed,
    frame: proto::DecideRequest,
    encode: bool,
) -> (Decision, Option<Lease>) {
    let request = Checked::new(frame).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    store.deciding(|world| {
        let decided = if encode {
            decide_encode(store, world, objects, &taken, &mut frames, &loads, &own)
        } else {
            decide_pair(store, world, objects, &taken, &mut frames, &loads, &own)
        };
        let (decision, booked) = decided.expect("the engine decides");
        let filed = issue_pair(store, world, objects, &taken, 1, &decision, booked)
            .expect("the store files the lease");
        (decision, filed.map(|(prefill, _)| prefill))
    })
}

fn decode_again_under(
    (store, objects, _): &Bed,
    lease: LeaseId,
    mut frame: proto::DecideRequest,
) -> Decision {
    frame.decode_of = Some(lease.0);
    frame.decode_later = false;
    frame.encode = None;
    frame.facts.as_mut().expect("facts").phase = proto::Phase::Decode.into();
    let request = Checked::new(frame).expect("a frame the record holds");
    let held = store
        .held_pair(GATEWAY, lease)
        .expect("the pair stands chosen");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    store
        .deciding(|world| {
            decide_decode(
                store,
                world,
                objects,
                &taken,
                held,
                &mut frames,
                &loads,
                &own,
            )
        })
        .expect("the engine decides")
        .0
}

#[test]
fn a_pair_frame_is_decided_by_the_binding_its_estimate_finds() {
    let spec = pair_estimating("pd-pair", false, "", r#"{ "pick": "random" }"#);
    let (bed, prefill, decode) = pair_bed_with_head(spec, false);
    let under = |frame| {
        let d = pair_decided(&bed, frame, false);
        assert!(d.pick().is_some(), "a pick: {d:?}");
        d.trace().made_under()
    };
    assert_eq!(
        under(pair_prompt(1, 512, false, false)),
        Some(P_PART),
        "half"
    );
    assert_eq!(
        under(pair_prompt(2, 384, false, false)),
        Some(P_PART),
        "least"
    );
    assert_eq!(
        under(pair_prompt(3, 383, false, false)),
        Some(P_WARM),
        "less"
    );
    let mut unheld = pair_prompt(4, 384, false, false);
    let fresh: Vec<u64> = (5_000..5_384).collect();
    unheld.facts.as_mut().expect("facts").block_hashes = fresh.clone();
    assert_eq!(
        stored_chain(&bed.2, decode, 1, &fresh),
        BatchOutcome::Applied
    );
    assert_eq!(under(unheld.clone()), Some(P_COLD), "decode cache ignored");
    let mut stateless = pair_prompt(5, 512, false, false);
    stateless.facts.as_mut().expect("facts").block_size = 0;
    assert_eq!(under(stateless), Some(P_PART), "by the view's block size");

    let (first, lease) = pair_filed(&bed, pair_prompt(6, 512, true, false), false);
    assert_eq!(first.trace().made_under(), Some(P_PART));
    let lease = lease.expect("a pair lease");
    let hand = open(&bed.0, GATEWAY);
    let dispatched = sent(&lease, proto::Side::Prefill, 0);
    lifecycle::dispatched(&bed.0, &hand, &dispatched, Instant::now()).expect("the frame reads");
    let whole = chain_of(6, 512);
    assert_eq!(
        stored_chain(&bed.2, prefill, 2, &whole),
        BatchOutcome::Applied
    );
    let second = decode_again_under(&bed, lease.id, pair_prompt(6, 512, false, false));
    assert_eq!(
        second.trace().made_under(),
        Some(P_DPART),
        "decode_again keeps dpart from the first estimate"
    );
}

#[test]
fn a_held_pair_frame_finds_at_its_turn_the_binding_of_its_first_estimate() {
    let spec = pair_estimating("pd-pair", true, "", r#"{ "pick": "random" }"#);
    let (bed, prefill, _) = pair_bed_with_head(spec, false);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let (first, lease) = pair_filed(&bed, pair_prompt(1, 512, false, false), false);
    assert_eq!(first.trace().made_under(), Some(P_PART));
    let first = lease.expect("a pair lease");

    let held = |ticket: Option<u64>| {
        let mut frame = pair_prompt(2, 512, false, false);
        frame.ticket = ticket;
        pair_decided(&bed, frame, false)
    };
    let ticket = ticket_of(&held(None));
    let whole = chain_of(2, 512);
    assert_eq!(
        stored_chain(&bed.2, prefill, 2, &whole),
        BatchOutcome::Applied
    );
    let mut arrival = pair_prompt(3, 512, false, false);
    arrival.facts.as_mut().expect("facts").block_hashes = whole;
    assert_eq!(
        pair_decided(&bed, arrival, false).trace().made_under(),
        Some(P_WARM),
        "held whole now"
    );
    assert_eq!(
        ticket_of(&held(Some(ticket))),
        ticket,
        "keeps first binding"
    );

    lifecycle::released(store, &hand, &a_released(first.id.0)).expect("the frame reads");
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    let turned = held(Some(ticket));
    assert!(turned.pick().is_some(), "its turn came: {turned:?}");
    assert_eq!(turned.trace().made_under(), Some(P_PART), "by part again");
}

#[test]
fn a_pair_frame_that_names_its_worker_takes_no_estimate_when_profile_reads_it() {
    let ring = r#"{ "score": ["consistent-hash"], "pick": "best" }"#;
    let (bed, _, _) = pair_bed_with_head(pair_estimating("pd-pair", false, NUMBERED, ring), false);
    let naming = |id: u8, number: u32| {
        let mut frame = pair_prompt(id, 512, false, false);
        frame.named_worker = Some(number);
        frame
    };
    assert_eq!(
        pair_decided(&bed, pair_prompt(1, 512, false, false), false)
            .trace()
            .made_under(),
        Some(P_PART),
        "estimated"
    );
    assert_eq!(
        pair_decided(&bed, naming(2, 0), false).trace().made_under(),
        Some(P_COLD),
        "whole when consistent-hash reads named worker"
    );

    let plain = r#"{ "pick": "round-robin" }"#;
    let (bed, _, _) = pair_bed_with_head(pair_estimating("pd-pair", false, NUMBERED, plain), false);
    assert_eq!(
        pair_decided(&bed, naming(3, 7), false).trace().made_under(),
        Some(P_PART),
        "round-robin ignores target and keeps estimate"
    );
}

#[test]
fn an_encode_frame_is_decided_by_the_binding_its_estimate_finds() {
    let spec = pair_estimating("epd", false, "", r#"{ "pick": "random" }"#);
    let (bed, prefill, _) = pair_bed_with_head(spec, true);
    let under = |frame| {
        let d = pair_decided(&bed, frame, true);
        assert!(d.pick().is_some(), "a pick: {d:?}");
        d.trace().made_under()
    };
    for items in [true, false] {
        assert_eq!(
            under(pair_prompt(1, 512, false, items)),
            Some(P_PART),
            "items={items}: half"
        );
        assert_eq!(
            under(pair_prompt(2, 383, false, items)),
            Some(P_WARM),
            "items={items}: under bound"
        );
        let mut unheld = pair_prompt(3, 384, false, items);
        unheld.facts.as_mut().expect("facts").block_hashes = (5_000..5_384).collect();
        assert_eq!(under(unheld), Some(P_COLD), "items={items}: whole");
    }
    let (first, lease) = pair_filed(&bed, pair_prompt(4, 512, true, false), true);
    assert_eq!(first.trace().made_under(), Some(P_PART));
    let lease = lease.expect("an epd lease");
    let hand = open(&bed.0, GATEWAY);
    let dispatched = sent(&lease, proto::Side::Prefill, 0);
    lifecycle::dispatched(&bed.0, &hand, &dispatched, Instant::now()).expect("the frame reads");
    let whole = chain_of(4, 512);
    assert_eq!(
        stored_chain(&bed.2, prefill, 2, &whole),
        BatchOutcome::Applied
    );
    let second = decode_again_under(&bed, lease.id, pair_prompt(4, 512, false, false));
    assert_eq!(
        second.trace().made_under(),
        Some(P_DPART),
        "decode_again keeps dpart"
    );
}

#[test]
fn an_encode_ring_lookup_reads_the_estimated_held_tokens() {
    let document = r#"{
      "apiVersion": "smg.policy/v1",
      "generation": 1,
      "profiles": {
        "enc_warm": { "score": ["consistent-hash"], "pick": "best" },
        "enc_cold": { "score": [{ "consistent-hash": { "prefix_tokens": 256 } }], "pick": "best" },
        "plain": { "pick": "round-robin" }
      },
      "bindings": [
        {
          "match": { "model": "model-http", "uncached_tokens": { "max": 4096 } },
          "plan": "epd",
          "profile": { "encode": "enc_warm", "prefill": "plain", "decode": "plain" }
        },
        {
          "match": { "model": "model-http" },
          "plan": "epd",
          "profile": { "encode": "enc_cold", "prefill": "plain", "decode": "plain" }
        }
      ]
    }"#;
    let document: PolicySpec = serde_json::from_str(document).expect("a policy document");
    let catalog = StageRegistry::builtin().asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates");
    let (bed, _, _) = pair_bed_with_head(spec, true);
    let (store, objects, _) = &bed;
    for extra in 1..4 {
        let key = format!("http://e{extra}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            engine_kind: "one".to_owned(),
            incarnation: 1,
            role: Role::Encode,
            wire_modes: WireModes::HTTP,
            models: vec![BOOKED.to_owned()],
            dp_size: 1,
            max_running: Some(4),
            encode: EncodeOffer {
                handoff: EncodeHandoff::Push,
                producer: true,
                consumer: false,
                connector: Some("a".to_owned()),
                references: false,
                contract: None,
            },
            signals: Signals {
                events: true,
                ..Signals::default()
            },
            ..WorkerFacts::default()
        };
        written_ready(store, objects, facts);
    }
    let placed_for = |id: u8, blocks: u64| {
        let mut frame = pair_prompt(id, blocks, false, true);
        frame.encode.as_mut().expect("encode").keys = (0..8)
            .map(|i| proto::Identity {
                form: Some(proto::identity::Form::Plain(format!("item-{i}"))),
            })
            .collect();
        let request = Checked::new(frame).expect("checked");
        let now = Instant::now();
        let taken = taken_at(&request, GATEWAY, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let (decision, _) = store
            .deciding(|world| {
                decide_encode(store, world, objects, &taken, &mut frames, &loads, &own)
            })
            .expect("the engine decides");
        assert!(decision.pick().is_some(), "epd pick: {decision:?}");
        frames
            .placement
            .placed
            .encoders()
            .iter()
            .map(|t| t.id)
            .collect::<Vec<_>>()
    };
    let short = placed_for(1, 256);
    let warm = placed_for(2, 512);
    assert_eq!(
        warm, short,
        "warm epd request must lend the same encoder ring as a short request matching enc_warm"
    );
}

#[test]
fn a_named_pairs_deferred_decode_reuses_its_first_estimate() {
    use crate::{
        engine::decision::PROFILE_OVERRIDE,
        service::controller::frame_decision::{estimate_taken, names_decode},
    };

    const ALT: u16 = 0;
    const DWARM: u16 = 3;

    let build = |plan: &str, cold_allowed: bool, warm_allowed: bool, ring: bool| {
        let encode = if plan == "epd" {
            r#", "encode": "enc""#
        } else {
            ""
        };
        let cold_ovr = if cold_allowed {
            r#", "override": "allowed""#
        } else {
            ""
        };
        let warm_ovr = if warm_allowed {
            r#", "override": "allowed""#
        } else {
            ""
        };
        let body = if ring {
            r#"{ "score": ["consistent-hash"], "pick": "best" }"#
        } else {
            r#"{ "pick": "random" }"#
        };
        let text = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "generation": 1,
              "plans": {{ "pd-pair": {{ "decode": "after-prefill" }} }},
              "view": {{ "max_block_hashes": 512{NUMBERED} }},
              "profiles": {{
                "alt": {body},
                "cold": {body},
                "dcold": {body},
                "dwarm": {body},
                "enc": {{ "pick": "random" }},
                "warm": {body}
              }},
              "bindings": [
                {{ "match": {{ "model": "{BOOKED}", "uncached_tokens": {{ "min": 2048 }} }},
                  "plan": "{plan}", "profile": {{ "prefill": "cold", "decode": "dcold"{encode} }}{cold_ovr} }},
                {{ "match": {{ "model": "{BOOKED}" }},
                  "plan": "{plan}", "profile": {{ "prefill": "warm", "decode": "dwarm"{encode} }}{warm_ovr} }}
              ]
            }}"#
        );
        let document: PolicySpec = serde_json::from_str(&text).expect("a policy document");
        let served = Controller::served_catalog(StageRegistry::builtin()).holding_requests();
        AppliedSpec::validate_in(&document, &served, &[]).expect("validates")
    };

    for (plan, encode) in [("pd-pair", false), ("epd", true)] {
        let (bed, prefill, _) = pair_bed_with_head(build(plan, false, true, false), encode);
        let hand = open(&bed.0, GATEWAY);

        let mut warm_frame = pair_prompt(1, 300, true, encode);
        warm_frame.named_profile = b"alt".to_vec();
        let (first, lease) = pair_filed(&bed, warm_frame, encode);
        assert_eq!(
            first.trace().made_under(),
            Some(ALT),
            "{plan}: warm prefill"
        );
        let lease = lease.expect("a pair lease");
        let dispatched = sent(&lease, proto::Side::Prefill, 0);
        lifecycle::dispatched(&bed.0, &hand, &dispatched, Instant::now()).expect("dispatched");
        let mut decode_frame = pair_prompt(1, 300, false, false);
        decode_frame.named_profile = b"alt".to_vec();
        let second = decode_again_under(&bed, lease.id, decode_frame);
        assert_ne!(second.trace().made_under(), Some(DWARM), "{plan}: not own");
        assert_eq!(second.trace().made_under(), Some(ALT), "{plan}: decode alt");

        let mut warm_bad = pair_prompt(2, 300, false, encode);
        warm_bad.named_profile = b"missing".to_vec();
        assert_eq!(
            shed_of(&pair_decided(&bed, warm_bad, encode)),
            Some((ShedReason::PolicyDeclined, PROFILE_OVERRIDE)),
            "{plan}: warm fallback declines unknown profile"
        );
        let mut cold_bad = pair_prompt(3, 512, false, encode);
        cold_bad.named_profile = b"missing".to_vec();
        assert!(
            pair_decided(&bed, cold_bad, encode).pick().is_some(),
            "{plan}: locked cold ignores unknown name"
        );

        let (cold_bed, cold_prefill, _) =
            pair_bed_with_head(build(plan, true, false, true), encode);
        let cold_hand = open(&cold_bed.0, GATEWAY);
        let mut cold_frame = pair_prompt(4, 512, true, encode);
        let fresh: Vec<u64> = (5_000..5_512).collect();
        cold_frame.facts.as_mut().expect("facts").block_hashes = fresh.clone();
        cold_frame.named_profile = b"alt".to_vec();
        let (cold_first, cold_lease) = pair_filed(&cold_bed, cold_frame, encode);
        assert_eq!(cold_first.trace().made_under(), Some(ALT), "{plan}: est 0");
        let cold_lease = cold_lease.expect("a pair lease");
        let dispatched = sent(&cold_lease, proto::Side::Prefill, 0);
        lifecycle::dispatched(&cold_bed.0, &cold_hand, &dispatched, Instant::now())
            .expect("dispatched");
        assert_eq!(
            stored_chain(&cold_bed.2, cold_prefill, 2, &fresh),
            BatchOutcome::Applied
        );
        let mut cold_decode = pair_prompt(4, 512, false, false);
        cold_decode.facts.as_mut().expect("facts").block_hashes = fresh;
        cold_decode.named_profile = b"alt".to_vec();
        let _ = estimate_taken();
        let second_zero = decode_again_under(&cold_bed, cold_lease.id, cold_decode);
        assert_eq!(estimate_taken(), 0, "{plan}: est 0 must not re-estimate");
        assert_eq!(
            second_zero.trace().made_under(),
            Some(ALT),
            "{plan}: decode alt with est 0"
        );

        let mut ring_decode = pair_prompt(5, 512, false, false);
        ring_decode.named_worker = Some(0);
        ring_decode.named_profile = b"alt".to_vec();
        let checked = Checked::new(ring_decode).expect("checked");
        let now = Instant::now();
        let taken = taken_at(&checked, GATEWAY, (now, now), None);
        let mut frames = FrameBuffers::default();
        let named_dec = cold_bed
            .0
            .deciding(|world| names_decode(world, &cold_bed.1, &taken, (4096, true), &mut frames));
        assert!(named_dec, "{plan}: names_decode honors override under est");

        let mut bad_ring = pair_prompt(6, 512, false, false);
        bad_ring.named_worker = Some(0);
        bad_ring.named_profile = b"missing".to_vec();
        let checked = Checked::new(bad_ring).expect("checked");
        let taken = taken_at(&checked, GATEWAY, (now, now), None);
        let bad_dec = cold_bed
            .0
            .deciding(|world| names_decode(world, &cold_bed.1, &taken, (4096, true), &mut frames));
        assert!(!bad_dec, "{plan}: unknown name declines names_decode");

        let ignored_dec = cold_bed
            .0
            .deciding(|world| names_decode(world, &cold_bed.1, &taken, (4096, false), &mut frames));
        assert!(
            ignored_dec,
            "{plan}: names_decode ignores frame profile when prefill did not accept one"
        );

        let _ = prefill;
    }
}

#[test]
fn a_targeted_and_named_frame_uses_its_whole_prompt_before_naming() {
    use crate::engine::decision::PROFILE_OVERRIDE;

    let single_text = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "view": {{ "max_block_hashes": 512{NUMBERED} }},
          "profiles": {{
            "cold": {{ "score": ["consistent-hash"], "pick": "best" }},
            "warm": {{ "score": ["consistent-hash"], "pick": "best" }}
          }},
          "bindings": [
            {{ "match": {{ "model": "{BOOKED}", "uncached_tokens": {{ "max": 4096 }} }},
              "profile": "warm", "override": "allowed" }},
            {{ "match": {{ "model": "{BOOKED}" }}, "profile": "cold" }}
          ]
        }}"#
    );
    let document: PolicySpec = serde_json::from_str(&single_text).expect("spec");
    let served_cat = Controller::served_catalog(StageRegistry::builtin()).holding_requests();
    let spec = AppliedSpec::validate_in(&document, &served_cat, &[]).expect("validates");
    let (bed, _) = holding_a_head(spec);

    let mut untargeted = prompt_of(1, 512);
    untargeted.named_profile = b"missing".to_vec();
    assert_eq!(
        shed_of(&answered(&bed, untargeted)),
        Some((ShedReason::PolicyDeclined, PROFILE_OVERRIDE)),
        "single untargeted warm matches allowed binding and rejects unknown name"
    );

    let mut targeted = prompt_of(2, 512);
    targeted.named_worker = Some(0);
    targeted.named_profile = b"missing".to_vec();
    assert_eq!(
        decided_under(&bed, targeted),
        Some(0),
        "single targeted uses whole prompt, matches locked cold, ignores unknown name"
    );

    let pair_text = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "view": {{ "max_block_hashes": 512{NUMBERED} }},
          "profiles": {{
            "cold": {{ "score": ["consistent-hash"], "pick": "best" }},
            "warm": {{ "score": ["consistent-hash"], "pick": "best" }}
          }},
          "bindings": [
            {{ "match": {{ "model": "{BOOKED}", "uncached_tokens": {{ "max": 4096 }} }},
              "plan": "pd-pair", "profile": {{ "prefill": "warm", "decode": "warm" }},
              "override": "allowed" }},
            {{ "match": {{ "model": "{BOOKED}" }},
              "plan": "pd-pair", "profile": {{ "prefill": "cold", "decode": "cold" }} }}
          ]
        }}"#
    );
    let document: PolicySpec = serde_json::from_str(&pair_text).expect("spec");
    let spec = AppliedSpec::validate_in(&document, &served_cat, &[]).expect("validates");
    let (pair_bed, _, _) = pair_bed_with_head(spec, false);

    let mut untargeted_pair = pair_prompt(3, 512, false, false);
    untargeted_pair.named_profile = b"missing".to_vec();
    assert_eq!(
        shed_of(&pair_decided(&pair_bed, untargeted_pair, false)),
        Some((ShedReason::PolicyDeclined, PROFILE_OVERRIDE)),
        "pair untargeted warm matches allowed binding and rejects unknown name"
    );

    let mut targeted_pair = pair_prompt(4, 512, false, false);
    targeted_pair.named_worker = Some(0);
    targeted_pair.named_profile = b"missing".to_vec();
    let picked = pair_decided(&pair_bed, targeted_pair, false);
    assert!(
        picked.pick().is_some(),
        "pair targeted must pick: {picked:?}"
    );
    assert_eq!(
        picked.trace().made_under(),
        Some(0),
        "pair targeted uses whole prompt, matches locked cold, ignores unknown name"
    );
}

#[test]
fn a_first_named_frame_keeps_the_base_document_at_the_head_of_each_list_cell() {
    let text = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": {{
            "first": {{ "filter": ["healthy"], "pick": "passthrough" }},
            "turns": {{ "filter": ["healthy"], "pick": "round-robin" }}
          }},
          "bindings": [{{ "match": {{ "model": "{MODEL}" }}, "profile": "first", "override": "allowed" }}]
        }}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("spec");
    let spec = staged(
        &document,
        &Controller::served_catalog(StageRegistry::builtin()),
    );
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    fleet(&store, &objects);
    side_member(&store, &objects, "p0", Role::Prefill, None);
    side_member(&store, &objects, "d0", Role::Decode, None);
    side_member(&store, &objects, "e0", Role::Encode, None);
    store.apply(spec).expect("above unbound");

    let mut frame = frame_for(MODEL, 1, 1);
    frame.named_profile = b"turns".to_vec();
    let now = Instant::now();
    let decision = served(&store, &objects, frame, GATEWAY, (now, now), None);
    assert!(decision.pick().is_some(), "first named pick: {decision:?}");

    let generation = generation_of(&objects, MODEL).expect("generation");
    store.with_snapshot(|world| {
        let base = world.front();
        for role in [Role::Single, Role::Prefill, Role::Decode, Role::Encode] {
            assert!(
                base.members_kept(objects.lent(&generation, role)).is_some(),
                "{role:?} cell head must be the shared base document"
            );
        }
    });
}

fn two_ring_places(bed: &Bed, prefix: &str) -> [u64; 2] {
    use crate::policies::consistent_hashing::LentRing;

    let generation = generation_of(&bed.1, BOOKED).expect("generation");
    let ring = bed.1.ring(&generation, BOOKED);
    let owner = |place: u64| {
        let mut url_out = String::new();
        ring.walk(place, &mut |url| {
            if url.starts_with(prefix) {
                url_out = url.to_owned();
                true
            } else {
                false
            }
        });
        url_out
    };
    let pos_a = 1_u64;
    let owner_a = owner(pos_a);
    let pos_b = (1_u64..10_000)
        .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .find(|&p| owner(p) != owner_a)
        .expect("two distinct ring owners");
    [pos_a, pos_b]
}

fn three_singles_and_two_places(bed: &Bed) -> [u64; 2] {
    for extra in 1..4 {
        let key = format!("http://events-{extra}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role: Role::Single,
            wire_modes: WireModes::HTTP,
            models: vec![BOOKED.to_owned()],
            dp_size: 1,
            signals: Signals {
                events: true,
                ..Signals::default()
            },
            ..WorkerFacts::default()
        };
        written_ready(&bed.0, &bed.1, facts);
    }
    two_ring_places(bed, "")
}

fn three_decodes_and_two_places(bed: &Bed) -> [u64; 2] {
    for idx in 1..4 {
        let key = format!("http://d{idx}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            engine_kind: "one".to_owned(),
            incarnation: 1,
            role: Role::Decode,
            wire_modes: WireModes::HTTP,
            models: vec![BOOKED.to_owned()],
            dp_size: 1,
            max_running: Some(4),
            signals: Signals {
                events: true,
                ..Signals::default()
            },
            ..WorkerFacts::default()
        };
        written_ready(&bed.0, &bed.1, facts);
    }
    two_ring_places(bed, "http://d")
}

#[test]
fn a_locked_warm_binding_uses_the_gateway_prefix_ring_when_ignoring_a_profile_header() {
    let text = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "view": {{ "max_block_hashes": 512 }},
          "profiles": {{
            "cold": {{ "filter": ["healthy"], "score": [{{ "consistent-hash": {{ "prefix_tokens": 256 }} }}], "pick": "best" }},
            "same": {{ "filter": ["healthy"], "score": [{{ "consistent-hash": {{ "prefix_tokens": 256 }} }}], "pick": "best" }},
            "warm": {{ "filter": ["healthy"], "score": [{{ "consistent-hash": {{ "prefix_tokens": 256 }} }}], "pick": "best" }}
          }},
          "bindings": [
            {{ "match": {{ "model": "{BOOKED}", "uncached_tokens": {{ "min": 6144 }} }},
              "profile": "cold", "override": "allowed" }},
            {{ "match": {{ "model": "{BOOKED}" }}, "profile": "warm" }}
          ]
        }}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("spec");
    let served_cat = Controller::served_catalog(StageRegistry::builtin());
    let spec = AppliedSpec::validate_in(&document, &served_cat, &[]).expect("validates");
    let (bed, _) = holding_a_head(spec);
    let places = three_singles_and_two_places(&bed);
    let warm_pick = |id: u8, place: u64, name: &[u8]| {
        let mut frame = keyed(prompt_of(id, 512), 17);
        frame.named_profile = name.to_vec();
        frame.facts.as_mut().expect("facts").ring_positions = vec![place];
        first(&answered(&bed, frame)).expect("warm pick")
    };
    let expected = [warm_pick(1, places[0], b""), warm_pick(2, places[1], b"")];
    assert_ne!(expected[0], expected[1], "two ring places pick two workers");
    let ignored = [
        warm_pick(3, places[0], b"missing"),
        warm_pick(4, places[1], b"missing"),
    ];
    assert_eq!(ignored, expected, "locked warm binding uses gateway ring");

    let cold_same = |id: u8, place: u64| {
        let mut frame = keyed(prompt_of(id, 512), 17);
        frame.named_profile = b"same".to_vec();
        let facts = frame.facts.as_mut().expect("facts");
        facts.block_hashes = (5_000..5_512).collect();
        facts.ring_positions = vec![place];
        first(&answered(&bed, frame)).expect("cold same pick")
    };
    assert_eq!(
        [cold_same(5, places[0]), cold_same(6, places[1])],
        expected,
        "matching prefix_tokens override uses gateway ring"
    );
}

#[test]
fn a_named_prefix_override_on_a_prompt_tokens_model_lends_its_ring_beside_another_models_estimate()
{
    let text = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "view": {{ "max_block_hashes": 512 }},
          "profiles": {{
            "p256": {{ "filter": ["healthy"], "score": [{{ "consistent-hash": {{ "prefix_tokens": 256 }} }}], "pick": "best" }},
            "p512": {{ "filter": ["healthy"], "score": [{{ "consistent-hash": {{ "prefix_tokens": 512 }} }}], "pick": "best" }}
          }},
          "bindings": [
            {{ "match": {{ "model": "{BOOKED}", "prompt_tokens": {{ "min": 1000 }} }},
              "profile": "p256", "override": "allowed" }},
            {{ "match": {{ "model": "{BOOKED}" }}, "profile": "p256" }},
            {{ "match": {{ "model": "other-model", "uncached_tokens": {{ "min": 64 }} }},
              "profile": "p256", "override": "allowed" }},
            {{ "match": {{ "model": "other-model" }}, "profile": "p256" }}
          ]
        }}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("spec");
    let served_cat = Controller::served_catalog(StageRegistry::builtin());
    let spec = AppliedSpec::validate_in(&document, &served_cat, &[]).expect("validates");
    let (bed, _) = holding_a_head(spec);
    let [pos_a, pos_b] = three_singles_and_two_places(&bed);
    let pick_for = |id: u8, place: u64| {
        let mut frame = keyed(prompt_of(id, 128), 17);
        frame.named_profile = b"p512".to_vec();
        let facts = frame.facts.as_mut().expect("facts");
        facts.prompt_tokens = 2_048;
        facts.ring_positions = vec![place];
        first(&answered(&bed, frame)).expect("named 512 pick")
    };
    assert_ne!(
        pick_for(1, pos_a),
        pick_for(2, pos_b),
        "controller must lend the gateway ring for a 512-token override on a prompt_tokens model"
    );
}

#[test]
fn a_deferred_decode_does_not_resurrect_a_profile_ignored_at_prefill_after_reload() {
    const COLD: u16 = 0;
    const DWARM: u16 = 2;
    const TURNS: u16 = 4;

    let build = |plan: &str, generation: u64, cold_min: u32| {
        let encode = if plan == "epd" {
            r#", "encode": "enc""#
        } else {
            ""
        };
        let text = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "generation": {generation},
              "plans": {{ "pd-pair": {{ "decode": "after-prefill" }} }},
              "view": {{ "max_block_hashes": 512 }},
              "profiles": {{
                "cold": {{ "pick": "random" }},
                "dcold": {{ "pick": "random" }},
                "dwarm": {{ "pick": "random" }},
                "enc": {{ "pick": "random" }},
                "turns": {{ "pick": "random" }},
                "warm": {{ "pick": "random" }}
              }},
              "bindings": [
                {{ "match": {{ "model": "{BOOKED}", "uncached_tokens": {{ "min": {cold_min} }} }},
                  "plan": "{plan}", "profile": {{ "prefill": "cold", "decode": "dcold"{encode} }} }},
                {{ "match": {{ "model": "{BOOKED}" }},
                  "plan": "{plan}", "profile": {{ "prefill": "warm", "decode": "dwarm"{encode} }},
                  "override": "allowed" }}
              ]
            }}"#
        );
        let document: PolicySpec = serde_json::from_str(&text).expect("spec");
        let served_cat = Controller::served_catalog(StageRegistry::builtin()).holding_requests();
        AppliedSpec::validate_in(&document, &served_cat, &[]).expect("validates")
    };

    for (plan, encode) in [("pd-pair", false), ("epd", true)] {
        let (bed, _, _) = pair_bed_with_head(build(plan, 1, 64), encode);
        let hand = open(&bed.0, GATEWAY);

        let mut cold_frame = pair_prompt(1, 8, true, encode);
        cold_frame.facts.as_mut().expect("facts").block_hashes = (9_001..=9_008).collect();
        cold_frame.named_profile = b"turns".to_vec();
        let (cold_first, cold_lease) = pair_filed(&bed, cold_frame, encode);
        assert_eq!(
            cold_first.trace().made_under(),
            Some(COLD),
            "{plan}: locked cold prefill ignores turns"
        );
        let cold_lease = cold_lease.expect("cold pair lease");
        let dispatched = sent(&cold_lease, proto::Side::Prefill, 0);
        lifecycle::dispatched(&bed.0, &hand, &dispatched, Instant::now()).expect("dispatched");

        let mut warm_frame = pair_prompt(2, 8, true, encode);
        warm_frame.named_profile = b"turns".to_vec();
        let (warm_first, warm_lease) = pair_filed(&bed, warm_frame, encode);
        assert_eq!(
            warm_first.trace().made_under(),
            Some(TURNS),
            "{plan}: allowed warm prefill accepts turns"
        );
        let warm_lease = warm_lease.expect("warm pair lease");
        let dispatched = sent(&warm_lease, proto::Side::Prefill, 0);
        lifecycle::dispatched(&bed.0, &hand, &dispatched, Instant::now()).expect("dispatched");

        bed.0.apply(build(plan, 2, 256)).expect("reloaded");

        let mut cold_decode = pair_prompt(1, 8, false, false);
        cold_decode.facts.as_mut().expect("facts").block_hashes = (9_001..=9_008).collect();
        cold_decode.named_profile = b"turns".to_vec();
        let cold_second = decode_again_under(&bed, cold_lease.id, cold_decode);
        assert_eq!(
            cold_second.trace().made_under(),
            Some(DWARM),
            "{plan}: deferred decode must not resurrect turns after reload raises threshold"
        );

        let mut warm_decode = pair_prompt(2, 8, false, false);
        warm_decode.named_profile = b"turns".to_vec();
        let warm_second = decode_again_under(&bed, warm_lease.id, warm_decode);
        assert_eq!(
            warm_second.trace().made_under(),
            Some(TURNS),
            "{plan}: accepted override still applies to deferred decode after reload"
        );
    }
}

#[test]
fn an_ignored_profile_keeps_its_key_ring_decode_owner_after_reload() {
    let build = |generation: u64, cold_min: u32| {
        let text = format!(
            r#"{{
              "apiVersion": "smg.policy/v1",
              "generation": {generation},
              "plans": {{ "pd-pair": {{ "decode": "after-prefill" }} }},
              "view": {{ "max_block_hashes": 512 }},
              "profiles": {{
                "base": {{ "filter": ["healthy"], "score": ["consistent-hash"], "pick": "best" }},
                "turns": {{ "filter": ["healthy"], "score": ["consistent-hash"], "pick": "best" }}
              }},
              "bindings": [
                {{ "match": {{ "model": "{BOOKED}", "uncached_tokens": {{ "min": {cold_min} }} }},
                  "plan": "pd-pair", "profile": {{ "prefill": "base", "decode": "base" }} }},
                {{ "match": {{ "model": "{BOOKED}" }},
                  "plan": "pd-pair", "profile": {{ "prefill": "base", "decode": "base" }},
                  "override": "allowed" }}
              ]
            }}"#
        );
        let document: PolicySpec = serde_json::from_str(&text).expect("spec");
        let served_cat = Controller::served_catalog(StageRegistry::builtin()).holding_requests();
        AppliedSpec::validate_in(&document, &served_cat, &[]).expect("validates")
    };

    let (bed, _, _) = pair_bed_with_head(build(1, 64), false);
    let [pos_a, pos_b] = three_decodes_and_two_places(&bed);

    let hand = open(&bed.0, GATEWAY);
    let make_frame = |id: u8, place: u64, name: &[u8], later: bool| {
        let mut frame = keyed(pair_prompt(id, 8, later, false), 17);
        frame.named_profile = name.to_vec();
        let facts = frame.facts.as_mut().expect("facts");
        facts.block_hashes = (9_001..=9_008).collect();
        facts.ring_positions = vec![place];
        frame
    };
    let mut leases = Vec::new();
    for (id, place, name) in [
        (1, pos_a, &b""[..]),
        (2, pos_b, &b""[..]),
        (3, pos_a, &b"turns"[..]),
        (4, pos_b, &b"turns"[..]),
    ] {
        let (_, lease) = pair_filed(&bed, make_frame(id, place, name, true), false);
        let lease = lease.expect("pair lease");
        let dispatched = sent(&lease, proto::Side::Prefill, 0);
        lifecycle::dispatched(&bed.0, &hand, &dispatched, Instant::now()).expect("dispatched");
        leases.push((id, place, name, lease.id));
    }

    bed.0.apply(build(2, 256)).expect("reloaded");

    let picks: Vec<WorkerId> = leases
        .into_iter()
        .map(|(id, place, name, lease_id)| {
            let decision = decode_again_under(&bed, lease_id, make_frame(id, place, name, false));
            pairs_of(&decision)[0].1
        })
        .collect();
    assert_ne!(picks[0], picks[1], "two key ring places pick two decodes");
    assert_eq!(
        (picks[2], picks[3]),
        (picks[0], picks[1]),
        "ignored profile must keep the same key-ring decode owner as an unnamed request after reload"
    );
}

fn prefix_reload_spec(
    generation: u64,
    locked_match: Option<&str>,
    turns_prefix: u32,
    boundaries: &str,
) -> AppliedSpec {
    let locked = locked_match.map_or_else(String::new, |cond| {
        format!(
            r#"{{ "match": {{ "model": "{BOOKED}", "uncached_tokens": {{ {cond} }} }},
              "plan": "pd-pair", "profile": {{ "prefill": "p256", "decode": "p256" }} }},"#
        )
    });
    let text = format!(
        r#"{{
          "apiVersion": "smg.policy/v1",
          "generation": {generation},
          "plans": {{ "pd-pair": {{ "decode": "after-prefill" }} }},
          "view": {{ "max_block_hashes": 512{boundaries} }},
          "profiles": {{
            "p256": {{ "filter": ["healthy"], "score": [{{ "consistent-hash": {{ "prefix_tokens": 256 }} }}], "pick": "best" }},
            "turns": {{ "filter": ["healthy"], "score": [{{ "consistent-hash": {{ "prefix_tokens": {turns_prefix} }} }}], "pick": "best" }}
          }},
          "bindings": [
            {locked}
            {{ "match": {{ "model": "{BOOKED}" }},
              "plan": "pd-pair", "profile": {{ "prefill": "p256", "decode": "p256" }},
              "override": "allowed" }}
          ]
        }}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("spec");
    let served_cat = Controller::served_catalog(StageRegistry::builtin()).holding_requests();
    AppliedSpec::validate_in(&document, &served_cat, &[]).expect("validates")
}

#[test]
fn an_ignored_profile_keeps_matching_and_drops_mismatched_prefix_rings_after_reload() {
    let (bed, _, _) =
        pair_bed_with_head(prefix_reload_spec(1, Some(r#""min": 64"#), 256, ""), false);
    let [pos_a, pos_b] = three_decodes_and_two_places(&bed);
    let hand = open(&bed.0, GATEWAY);

    #[derive(Clone, Copy)]
    enum Kind {
        Unkeyed,
        Session,
        Rid,
        Text,
    }
    let make_frame = |id: u8, blocks: u64, kind: Kind, places: &[u64], later: bool| {
        let mut frame = pair_prompt(id, blocks, later, false);
        if matches!(kind, Kind::Session | Kind::Rid) {
            frame = keyed(frame, 17);
        }
        frame.named_profile = b"turns".to_vec();
        let facts = frame.facts.as_mut().expect("facts");
        facts.session_key_from_rid = matches!(kind, Kind::Rid);
        if matches!(kind, Kind::Text) {
            facts.hash_kind = proto::HashKind::Text.into();
            facts.block_size = BLOCK * 4;
        }
        facts.block_hashes = (9_001..9_001 + blocks).collect();
        facts.ring_positions = places.to_vec();
        frame
    };
    let file_pair = |id: u8, blocks: u64, kind: Kind| {
        let (_, lease) = pair_filed(&bed, make_frame(id, blocks, kind, &[pos_a], true), false);
        let lease = lease.expect("pair lease");
        let dispatched = sent(&lease, proto::Side::Prefill, 0);
        lifecycle::dispatched(&bed.0, &hand, &dispatched, Instant::now()).expect("dispatched");
        lease.id
    };

    let long_unkeyed = file_pair(1, 20, Kind::Unkeyed);
    let short_unkeyed = file_pair(2, 8, Kind::Unkeyed);
    let long_keyed = file_pair(3, 20, Kind::Session);
    let long_rid = file_pair(4, 20, Kind::Rid);
    let short_text = file_pair(5, 8, Kind::Text);
    let edge_text = file_pair(6, 16, Kind::Text);
    let edge_unkeyed = file_pair(7, 16, Kind::Unkeyed);
    let bounded_short_text = file_pair(8, 20, Kind::Text);
    let bounded_long_text = file_pair(9, 80, Kind::Text);
    let multi_boundary_text = file_pair(10, 24, Kind::Text);

    let decode_places = |lease: LeaseId, id: u8, blocks: u64, kind: Kind, a: &[u64], b: &[u64]| {
        let pick = |places: &[u64]| {
            let decision =
                decode_again_under(&bed, lease, make_frame(id, blocks, kind, places, false));
            pairs_of(&decision)[0].1
        };
        (pick(a), pick(b))
    };
    let decode_pair = |lease: LeaseId, id: u8, blocks: u64, kind: Kind| {
        decode_places(lease, id, blocks, kind, &[pos_a], &[pos_b])
    };

    bed.0
        .apply(prefix_reload_spec(2, None, 256, ""))
        .expect("reloaded same prefix");
    let (same_a, same_b) = decode_pair(long_unkeyed, 1, 20, Kind::Unkeyed);
    assert_ne!(
        same_a, same_b,
        "matching prefix_tokens rule must keep the lent decode ring after reload"
    );

    bed.0
        .apply(prefix_reload_spec(3, None, 512, ""))
        .expect("reloaded deeper prefix");
    let (short_a, short_b) = decode_pair(short_unkeyed, 2, 8, Kind::Unkeyed);
    assert_ne!(
        short_a, short_b,
        "short unkeyed prompt (<= both depths) must keep the lent decode ring under 256 vs 512"
    );
    let (edge_tok_a, edge_tok_b) = decode_pair(edge_unkeyed, 7, 16, Kind::Unkeyed);
    assert_ne!(
        edge_tok_a, edge_tok_b,
        "unkeyed token prompt at exact shallow depth (256) must keep the lent ring under 256 vs 512"
    );
    let (keyed_a, keyed_b) = decode_pair(long_keyed, 3, 20, Kind::Session);
    assert_ne!(
        keyed_a, keyed_b,
        "non-RID session key must keep the lent decode ring under 256 vs 512"
    );
    let (diff_a, diff_b) = decode_pair(long_unkeyed, 1, 20, Kind::Unkeyed);
    assert_eq!(
        diff_a, diff_b,
        "long unkeyed prompt (> 256 tokens) must drop the incompatible lent ring under 256 vs 512"
    );
    let (rid_a, rid_b) = decode_pair(long_rid, 4, 20, Kind::Rid);
    assert_eq!(
        rid_a, rid_b,
        "long RID-keyed prompt (> 256 tokens) must drop the incompatible lent ring under 256 vs 512"
    );
    let (text_short_a, text_short_b) = decode_pair(short_text, 5, 8, Kind::Text);
    assert_ne!(
        text_short_a, text_short_b,
        "short unkeyed text prompt (< 256 tokens) must keep the lent decode ring under 256 vs 512"
    );
    let (text_edge_a, text_edge_b) = decode_pair(edge_text, 6, 16, Kind::Text);
    assert_eq!(
        text_edge_a, text_edge_b,
        "text prompt at 256 floored tokens can span 1027 ASCII chars and must drop the lent ring"
    );

    bed.0
        .apply(prefix_reload_spec(
            4,
            None,
            512,
            r#", "boundaries": [64, 128]"#,
        ))
        .expect("reloaded deeper prefix with shared boundaries");
    let (bounded_a, bounded_b) = decode_pair(long_unkeyed, 1, 20, Kind::Unkeyed);
    assert_ne!(
        bounded_a, bounded_b,
        "long unkeyed prompt reaching shared boundaries must keep the lent ring under 256 vs 512"
    );

    bed.0
        .apply(prefix_reload_spec(5, None, 512, r#", "boundaries": [320]"#))
        .expect("reloaded deeper prefix with 320 boundary");
    let (bshort_a, bshort_b) = decode_pair(bounded_short_text, 8, 20, Kind::Text);
    assert_eq!(
        bshort_a, bshort_b,
        "320-token text with one ring position can miss boundary 320 and must drop the lent ring"
    );
    let (blong_a, blong_b) = decode_pair(bounded_long_text, 9, 80, Kind::Text);
    assert_ne!(
        blong_a, blong_b,
        "1280-token text always reaches boundary 320 even at 4 bytes/char and must keep the ring"
    );

    bed.0
        .apply(prefix_reload_spec(
            6,
            None,
            512,
            r#", "boundaries": [320, 384]"#,
        ))
        .expect("reloaded deeper prefix with [320, 384] boundaries");
    let (multi_a, multi_b) = decode_places(
        multi_boundary_text,
        10,
        24,
        Kind::Text,
        &[pos_a, pos_b],
        &[pos_b, pos_a],
    );
    assert_ne!(
        multi_a, multi_b,
        "384-token text stating two shared boundary positions must keep the lent ring"
    );
    let (single_a, single_b) = decode_pair(multi_boundary_text, 10, 24, Kind::Text);
    assert_eq!(
        single_a, single_b,
        "384-token text stating one ring position can be a depth fallback and must drop the ring"
    );
}

#[test]
fn an_ignored_profile_keeps_a_zero_count_text_prefix_ring_after_reload() {
    let (bed, _, _) =
        pair_bed_with_head(prefix_reload_spec(1, Some(r#""max": 64"#), 256, ""), false);
    let [pos_a, pos_b] = three_decodes_and_two_places(&bed);
    let hand = open(&bed.0, GATEWAY);

    let make_frame = |id: u8, text: bool, place: u64, later: bool| {
        let mut frame = pair_prompt(id, 1, later, false);
        frame.named_profile = b"turns".to_vec();
        let facts = frame.facts.as_mut().expect("facts");
        facts.prompt_tokens = 0;
        facts.block_hashes = vec![9_001];
        if text {
            facts.hash_kind = proto::HashKind::Text.into();
            facts.block_size = BLOCK * 4;
        }
        facts.ring_positions = vec![place];
        frame
    };
    let file_pair = |id: u8, text: bool| {
        let (decision, lease) = pair_filed(&bed, make_frame(id, text, pos_a, true), false);
        assert_eq!(
            decision.trace().made_under(),
            Some(0),
            "prefill must match the locked uncached_tokens.max binding"
        );
        let lease = lease.expect("pair lease");
        let dispatched = sent(&lease, proto::Side::Prefill, 0);
        lifecycle::dispatched(&bed.0, &hand, &dispatched, Instant::now()).expect("dispatched");
        lease.id
    };

    let text_lease = file_pair(1, true);
    let token_lease = file_pair(2, false);

    bed.0
        .apply(prefix_reload_spec(2, None, 512, ""))
        .expect("reloaded deeper prefix");

    let decode_pair = |lease: LeaseId, id: u8, text: bool| {
        let pick = |place: u64| {
            let decision = decode_again_under(&bed, lease, make_frame(id, text, place, false));
            pairs_of(&decision)[0].1
        };
        (pick(pos_a), pick(pos_b))
    };

    let (text_a, text_b) = decode_pair(text_lease, 1, true);
    assert_ne!(
        text_a, text_b,
        "zero-count unkeyed text prompt (e.g. 2-byte \"hi\") must keep the lent decode ring"
    );
    let (tok_a, tok_b) = decode_pair(token_lease, 2, false);
    assert_eq!(
        tok_a, tok_b,
        "zero-count token frame must drop the lent decode ring when prefix depths differ"
    );
}
