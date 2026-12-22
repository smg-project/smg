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
