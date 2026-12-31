use std::{
    collections::BTreeSet,
    sync::Arc,
    time::{Duration, Instant},
};

use parking_lot::Mutex;

use super::{
    alone_at, file, first, frame_for, holder, keyed, preset, served, served_alone, served_booked,
    shed_of, side_member, staged, Shed, GATEWAY, OTHER, PAIRED,
};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::{Decision, ShedReason},
        framework::Filter,
        view::{Candidate, Constraints, RequestFacts, Role, WireModes, WorkerId},
    },
    service::proto,
    stages::{lifecycle::Lifecycle, registry::StageRegistry},
    store::{GatewayId, MemoryStore},
    worker_host::{Members, Objects},
};

mod pair;

const MISSED: Option<(ShedReason, &str)> = Some((ShedReason::NoEndpoints, "target-worker"));

fn naming(mut frame: proto::DecideRequest, number: u32) -> proto::DecideRequest {
    frame.named_worker = Some(number);
    frame
}

fn store_under(name: &str) -> Arc<MemoryStore> {
    let store = Arc::new(MemoryStore::new());
    store
        .apply(preset(name, 1))
        .expect("above the unbound start");
    MemoryStore::set_term(&store, 1);
    store
}

fn ring_store() -> Arc<MemoryStore> {
    store_under("consistent_hashing")
}

fn list_order(
    objects: &Objects<Members>,
    role: Role,
    members: &[(&str, WorkerId)],
) -> Vec<WorkerId> {
    let generation = objects.registry().model_generation(PAIRED);
    let generation = generation.expect("the model's members");
    let lent = objects.lent(&generation, role);
    let named = |url: &str| {
        let member = |&&(name, _): &&(&str, WorkerId)| format!("http://{name}:8000") == url;
        let found = members.iter().find(member);
        found.expect("a member of the case").1
    };
    let order: Vec<WorkerId> = lent.workers.iter().map(|at| named(at.url())).collect();
    assert_eq!(order.len(), members.len(), "the list holds each member");
    order
}

fn reached_by(answer: &Decision) -> Result<WorkerId, Shed> {
    first(answer).ok_or_else(|| shed_of(answer))
}

#[test]
fn a_frame_that_names_its_worker_is_answered_the_worker_its_number_reaches() {
    let store = ring_store();
    let objects = holder(&store);
    let member = |name: &'static str| {
        (
            name,
            side_member(&store, &objects, name, Role::Single, None),
        )
    };
    let members = ["s0", "s1", "s2", "s3", "s4"].map(member);
    let order = list_order(&objects, Role::Single, &members);
    let now = Instant::now();
    let asked = |frame: proto::DecideRequest| {
        let (answer, booked) = served_booked(&store, &objects, frame, GATEWAY, (now, now), None);
        let Decision::Pick(pick) = &answer else {
            panic!("no pick: {answer:?}");
        };
        (first(&answer), pick.targets.len(), booked.session.is_none())
    };
    let mut owners = BTreeSet::new();
    for key in 1..=6_u64 {
        let unnamed = keyed(frame_for(PAIRED, 1, key), key);
        let (owner, targets, unkeyed) = asked(unnamed.clone());
        assert!(targets > 1, "key {key}: a whole decision's alternates");
        assert!(!unkeyed, "key {key}: its lease counts for it");
        owners.insert(owner);
        for (place, &worker) in (0..).zip(&order) {
            let answer = asked(naming(unnamed.clone(), place));
            assert_eq!(answer, (Some(worker), 1, false), "key {key}, place {place}");
        }
    }
    assert!(owners.len() > 1, "the keys have more than one owner");
    for (place, &worker) in (0..).zip(&order) {
        let answer = asked(naming(frame_for(PAIRED, 1, 7), place));
        assert_eq!(answer, (Some(worker), 1, true), "no key, place {place}");
    }
}

#[test]
fn a_number_that_reaches_no_worker_is_shed_under_target_worker() {
    let store = ring_store();
    let objects = holder(&store);
    for name in ["s0", "s1", "s2"] {
        side_member(&store, &objects, name, Role::Single, None);
    }
    let now = Instant::now();
    for number in [3, 4, 1 << 20, u32::MAX] {
        for frame in [frame_for(PAIRED, 1, 9), keyed(frame_for(PAIRED, 1, 9), 9)] {
            let frame = naming(frame, number);
            let answer = served(&store, &objects, frame, GATEWAY, (now, now), None);
            assert_eq!(shed_of(&answer), MISSED, "{number}");
        }
    }
}

#[test]
fn native_hard_exclusions_skip_excluded_workers_during_named_target_count() {
    use smg_worker::realtime::{
        NativeRealtimeCapabilities, RealtimeAudioEncoding, RealtimeAudioFormat, RealtimeOperation,
        RealtimeSessionLimits, RealtimeTurnDetection, REALTIME_NATIVE_CAPABILITIES_LABEL,
        REALTIME_PROTOCOL_VERSION,
    };

    use crate::store::{Registrant, WorkerFacts};

    let store = ring_store();
    let objects = holder(&store);
    let pcm = RealtimeAudioFormat {
        encoding: RealtimeAudioEncoding::PcmS16le,
        sample_rate_hz: 16_000,
        channels: 1,
    };
    let encoded = NativeRealtimeCapabilities {
        protocol_version: REALTIME_PROTOCOL_VERSION,
        min_protocol_version: REALTIME_PROTOCOL_VERSION,
        max_protocol_version: REALTIME_PROTOCOL_VERSION,
        engine: "vllm".to_owned(),
        model_id: PAIRED.to_owned(),
        model_revision: String::new(),
        operations: vec![RealtimeOperation::Transcription],
        supported_input_formats: vec![pcm],
        native_input_format: pcm,
        supported_turn_detection: vec![RealtimeTurnDetection::Manual],
        max_sessions: 4,
        data_parallel_size: 1,
        available_dp_ranks: vec![0],
        limits: RealtimeSessionLimits::default(),
        emits_provisional_partials: false,
        supports_language_hint: false,
        supports_prompt_hint: false,
        emits_pre_commit_partials: false,
        segment_duration_ms: None,
    }
    .encode_label()
    .expect("encode caps");
    let mut members = Vec::new();
    for name in ["n0", "n1", "n2"] {
        let key = format!("grpc://{name}:50051");
        let mut facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            wire_modes: WireModes::GRPC,
            models: vec![PAIRED.to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        };
        facts.labels.insert(
            REALTIME_NATIVE_CAPABILITIES_LABEL.to_owned(),
            encoded.clone(),
        );
        let id = objects
            .upsert(&store, facts, Registrant::Control)
            .expect("upsert")
            .id();
        let row = objects.read_row(id).expect("row");
        objects.connect_row(&store, id, row.revision);
        members.push((name, id));
    }
    let generation = objects
        .registry()
        .model_generation(PAIRED)
        .expect("generation");
    let lent = objects.lent(&generation, Role::Single);
    let order: Vec<WorkerId> = lent
        .workers
        .iter()
        .map(|w| {
            members
                .iter()
                .find(|(name, _)| format!("grpc://{name}:50051") == w.url())
                .expect("member")
                .1
        })
        .collect();
    let now = Instant::now();
    let ask_named = |number: u32, tried: Vec<u64>, tried_engines: Vec<u64>| {
        let mut frame = naming(keyed(frame_for(PAIRED, 1, 11), 11), number);
        frame.demands = Some(proto::Demands {
            native_realtime: true,
            ..proto::Demands::default()
        });
        frame.facts.as_mut().expect("facts").tried = tried;
        frame.tried_engines = tried_engines;
        served(&store, &objects, frame, GATEWAY, (now, now), None)
    };
    // Excluding order[0] via `tried`: ordinal 0 reaches order[1], ordinal 1 reaches order[2],
    // ordinal 2 sheds under target-worker (matching local `target::single`).
    assert_eq!(
        first(&ask_named(0, vec![order[0].0], vec![])),
        Some(order[1])
    );
    assert_eq!(
        first(&ask_named(1, vec![order[0].0], vec![])),
        Some(order[2])
    );
    assert_eq!(shed_of(&ask_named(2, vec![order[0].0], vec![])), MISSED);
    // Same via `tried_engines`:
    assert_eq!(
        first(&ask_named(0, vec![], vec![order[0].0])),
        Some(order[1])
    );
    assert_eq!(
        first(&ask_named(1, vec![], vec![order[0].0])),
        Some(order[2])
    );
}

/// The number counts, in list order, the workers the asking gateway can be sent to, passing over
/// one another gateway alone dials, one under this gateway's standing veto, an unavailable one.
#[test]
fn a_standing_veto_ahead_of_the_place_moves_the_count() {
    let store = ring_store();
    let objects = holder(&store);
    let member = |name: &'static str, only| {
        (
            name,
            side_member(&store, &objects, name, Role::Single, only),
        )
    };
    let members = [
        member("s0", None),
        member("s1", None),
        member("s2", Some(OTHER)),
        member("s3", None),
        member("s4", None),
    ];
    let order = list_order(&objects, Role::Single, &members);
    let theirs = members[2].1;
    let dialed: Vec<WorkerId> = order.iter().copied().filter(|&id| id != theirs).collect();
    let now = Instant::now();
    let reached = |gateway: GatewayId, number: u32, at: Instant| {
        let frame = naming(frame_for(PAIRED, 1, 3), number);
        reached_by(&served(&store, &objects, frame, gateway, (at, at), None))
    };
    for (number, &worker) in (0..).zip(&dialed) {
        assert_eq!(reached(GATEWAY, number, now), Ok(worker), "{number}");
    }
    assert_eq!(reached(GATEWAY, 4, now), Err(MISSED), "it dials four");
    for (number, &worker) in (0..).zip(&order) {
        assert_eq!(reached(OTHER, number, now), Ok(worker), "theirs, {number}");
    }

    store.gateway_veto(GATEWAY, dialed[0], Some(now + Duration::from_secs(60)));
    assert_eq!(reached(GATEWAY, 0, now), Ok(dialed[1]), "behind the veto");
    assert_eq!(reached(GATEWAY, 2, now), Ok(dialed[3]));
    assert_eq!(reached(GATEWAY, 3, now), Err(MISSED), "three are left");
    assert_eq!(reached(OTHER, 0, now), Ok(order[0]), "the veto is its own");
    let ended = now + Duration::from_secs(61);
    assert_eq!(
        reached(GATEWAY, 0, ended),
        Ok(dialed[0]),
        "a veto that ended"
    );

    let (name, vetoed) = members
        .iter()
        .find(|(_, id)| *id == dialed[1])
        .expect("a member");
    let object = objects
        .registry()
        .get_by_url(&format!("http://{name}:8000"));
    let object = object.expect("its object");
    object.set_overloaded(true);
    assert!(!object.is_available(), "over its thresholds");
    assert_eq!(
        reached(GATEWAY, 1, ended),
        Ok(dialed[2]),
        "behind {vetoed:?}"
    );
    assert_eq!(reached(GATEWAY, 3, ended), Err(MISSED), "three are left");
    object.set_overloaded(false);
    assert_eq!(reached(GATEWAY, 1, ended), Ok(dialed[1]), "available again");
}

#[test]
fn where_no_worker_can_be_counted_the_request_leaves_its_hold_with_no_key() {
    let store = ring_store();
    let objects = holder(&store);
    let names = ["s0", "s1", "s2", "s3"];
    let members = names.map(|name| side_member(&store, &objects, name, Role::Single, None));
    let now = Instant::now();
    let held = members.iter().zip([3_u64, 2, 0, 1]);
    let targets = held.flat_map(|(&member, held)| (0..held).map(move |_| member));
    for (target, id) in targets.zip(1..) {
        file(&store, id, target, now);
    }
    for name in names {
        let object = objects
            .registry()
            .get_by_url(&format!("http://{name}:8000"));
        object.expect("its object").set_overloaded(true);
    }
    let asked = |frame: proto::DecideRequest| {
        let (answer, booked) = served_booked(&store, &objects, frame, GATEWAY, (now, now), None);
        (first(&answer), booked.session.is_none())
    };
    for number in [0, 3, 9, u32::MAX] {
        let (pick, unkeyed) = asked(naming(frame_for(PAIRED, 1, 5), number));
        assert!(pick.is_some() && unkeyed, "{number}");
    }
    for key in 1..=6_u64 {
        let unnamed = keyed(frame_for(PAIRED, 1, key), key);
        let (owner, unkeyed) = asked(unnamed.clone());
        assert!(owner.is_some() && !unkeyed, "key {key}: its owner's lease");
        let (pick, unkeyed) = asked(naming(unnamed, 0));
        assert!(
            pick.is_some() && unkeyed,
            "key {key}: no key crosses the hold"
        );
    }
}

#[derive(Debug)]
struct Refuses(Arc<Mutex<Option<WorkerId>>>);

impl Lifecycle for Refuses {}

impl Filter for Refuses {
    fn name(&self) -> &'static str {
        "refuses"
    }

    fn keep(&self, _: &RequestFacts<'_>, candidate: &Candidate, _: &Constraints<'_>) -> bool {
        Some(candidate.id) != *self.0.lock()
    }
}

/// Where a filter of the frame's profile refuses the worker the number reaches, the request is shed
/// under `target-worker`, not the filter's name, and moves to no other worker.
#[test]
fn a_named_worker_its_decision_refuses_is_shed_under_target_worker() {
    let refused = Arc::new(Mutex::new(None));
    let mut catalog = StageRegistry::builtin();
    let held = Arc::clone(&refused);
    let stage = move || -> Box<dyn Filter> { Box::new(Refuses(Arc::clone(&held))) };
    catalog.filter("refuses", stage).expect("a free name");
    let mut document = PolicySpec::preset("consistent_hashing").expect("a preset of this build");
    document.generation = 1;
    let profile = document.profiles.get_mut("consistent_hashing");
    let profile = profile.expect("the preset's profile");
    profile.filter.push("refuses".into());
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(staged(&document, &catalog))
        .expect("above the unbound start");
    let member = |name: &'static str| {
        (
            name,
            side_member(&store, &objects, name, Role::Single, None),
        )
    };
    let members = ["s0", "s1", "s2"].map(member);
    let order = list_order(&objects, Role::Single, &members);
    let now = Instant::now();
    let reached = |named: Option<u32>| {
        let frame = frame_for(PAIRED, 1, 4);
        let frame = match named {
            Some(number) => naming(frame, number),
            None => frame,
        };
        reached_by(&served(&store, &objects, frame, GATEWAY, (now, now), None))
    };
    assert_eq!(reached(Some(1)), Ok(order[1]), "no worker refused yet");
    *refused.lock() = Some(order[1]);
    assert_eq!(reached(Some(1)), Err(MISSED), "its worker or none");
    let frame = naming(frame_for(PAIRED, 1, 4), 1);
    let answer = served(&store, &objects, frame, GATEWAY, (now, now), None);
    let Decision::Shed(shed) = answer else {
        panic!("a shed, not {answer:?}");
    };
    assert_eq!(shed.trace.made_under(), Some(0), "the decision's own trace");
    assert_eq!(reached(Some(0)), Ok(order[0]));
    assert_eq!(reached(Some(2)), Ok(order[2]));
    let unnamed = reached(None).expect("a pick among the two kept");
    assert_ne!(unnamed, order[1]);
}

#[test]
fn a_number_is_not_read_under_a_view_that_names_no_target_source() {
    let store = store_under("round_robin");
    let objects = holder(&store);
    for name in ["s0", "s1", "s2", "s3"] {
        side_member(&store, &objects, name, Role::Single, None);
    }
    let now = Instant::now();
    let named = |number: Option<u32>| -> BTreeSet<WorkerId> {
        let turns = (1..=16).map(|n| {
            let frame = frame_for(PAIRED, n, u64::from(n));
            let frame = match number {
                Some(number) => naming(frame, number),
                None => frame,
            };
            let answer = served(&store, &objects, frame, GATEWAY, (now, now), None);
            first(&answer).expect("a pick")
        });
        turns.collect()
    };
    assert_eq!(named(Some(2)).len(), 4, "the number holds no frame");
    assert_eq!(named(Some(u32::MAX)).len(), 4, "and sheds none");
    assert_eq!(named(None).len(), 4);
}

#[test]
fn a_frames_number_holds_it_where_its_own_facts_find_the_ring() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"routing_key":{"sources":[{"header":"x-talk"},
          {"header":"x-smg-target-worker","target":true}]}},
        "profiles":{
          "ring":{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"},
          "turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"ring"},
          {"match":{"model":"*"},"profile":"turns"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let catalog = StageRegistry::builtin().keying_by_binding();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let store = Arc::new(MemoryStore::new());
    let spec = spec.expect("the document validates");
    store.apply(spec).expect("above the unbound start");
    MemoryStore::set_term(&store, 1);
    let objects = holder(&store);
    let member = |name: &'static str| {
        (
            name,
            side_member(&store, &objects, name, Role::Single, None),
        )
    };
    let members = ["s0", "s1", "s2", "s3"].map(member);
    let order = list_order(&objects, Role::Single, &members);
    let now = Instant::now();
    let reached = |id: u8, tokens: u32, number: Option<u32>| {
        let mut frame = frame_for(PAIRED, id, u64::from(id));
        frame.named_worker = number;
        let facts = frame.facts.as_mut().expect("the frame's facts");
        facts.prompt_tokens = tokens;
        reached_by(&served(&store, &objects, frame, GATEWAY, (now, now), None))
    };
    for id in 1..=16 {
        for (place, &worker) in (0..).zip(&order) {
            assert_eq!(reached(id, 8, Some(place)), Ok(worker), "{id}, {place}");
        }
        assert_eq!(reached(id, 8, Some(4)), Err(MISSED), "{id}");
    }

    let turns = |number| -> Vec<_> {
        (1..=16)
            .map(|id| reached(id, 7, number).expect("a turn"))
            .collect()
    };
    let plain = turns(None);
    let start = order.iter().position(|&id| id == plain[0]);
    let start = start.expect("a member");
    for (turn, &worker) in plain.iter().enumerate().skip(1) {
        assert_eq!(worker, order[(start + turn) % order.len()]);
    }
    for number in 0..4 {
        assert_eq!(turns(Some(number)), plain, "{number}");
    }
    assert_eq!(turns(Some(4)), plain, "a number past the list");
}

#[test]
fn a_frame_that_stands_alone_counts_over_its_own_phases_list() {
    let store = ring_store();
    let objects = holder(&store);
    let member = |name: &'static str, role| (name, side_member(&store, &objects, name, role, None));
    let (prefill, decode) = (Role::Prefill, Role::Decode);
    let prefills = ["p0", "p1", "p2"].map(|name| member(name, prefill));
    let decodes = ["d0", "d1"].map(|name| member(name, decode));
    member("s0", Role::Single);
    let ahead = list_order(&objects, prefill, &prefills);
    let behind = list_order(&objects, decode, &decodes);
    let now = Instant::now();
    let reached = |phase: proto::Phase, number: u32| {
        let frame = naming(alone_at(1, phase), number);
        reached_by(&served_alone(&store, &objects, frame, (GATEWAY, now), None))
    };
    for (number, &worker) in (0..).zip(&ahead) {
        assert_eq!(reached(proto::Phase::Prefill, number), Ok(worker));
    }
    assert_eq!(reached(proto::Phase::Prefill, 3), Err(MISSED));
    for (number, &worker) in (0..).zip(&behind) {
        assert_eq!(reached(proto::Phase::Decode, number), Ok(worker));
    }
    assert_eq!(reached(proto::Phase::Decode, 2), Err(MISSED));
}

/// The number counts the workers that meet the frame's hard demands and the gateway can be sent to;
/// a frame whose runtime no worker states is shed under the demand's own stage.
#[test]
fn the_number_counts_among_the_workers_that_meet_the_frames_demands() {
    use super::{demanding, stating_member};
    use crate::engine::DemandFacts;

    let store = ring_store();
    let objects = holder(&store);
    let stating = |name: &'static str, runtime: u32, only| {
        let stated = DemandFacts {
            runtime,
            ..DemandFacts::default()
        };
        let id = stating_member(&store, &objects, name, Role::Single, only, stated);
        ((name, id), runtime)
    };
    let stated = [
        stating("s0", 1, None),
        stating("s1", 2, None),
        stating("s2", 1, None),
        stating("s3", 2, None),
        stating("s4", 2, None),
        stating("s5", 1, None),
        stating("s6", 2, Some(OTHER)),
    ];
    let members = stated.map(|(member, _)| member);
    let theirs = members[6].1;
    let order = list_order(&objects, Role::Single, &members);
    let dialed: Vec<WorkerId> = order.iter().copied().filter(|&id| id != theirs).collect();
    let on = |runtime: u32| -> Vec<WorkerId> {
        let states = |id: &WorkerId| {
            let told = stated.iter().find(|((_, member), _)| member == id);
            told.is_some_and(|(_, told)| *told == runtime)
        };
        dialed.iter().copied().filter(states).collect()
    };
    let now = Instant::now();
    let reached = |number: u32, runtime: u32| {
        let demands = proto::Demands {
            runtime,
            ..proto::Demands::default()
        };
        let frame = demanding(naming(frame_for(PAIRED, 1, 3), number), demands);
        reached_by(&served(&store, &objects, frame, GATEWAY, (now, now), None))
    };
    let (two, one) = (on(2), on(1));
    assert_eq!((two.len(), one.len()), (3, 3));
    for (number, &worker) in (0..).zip(&two) {
        assert_eq!(reached(number, 2), Ok(worker), "the runtime 2, {number}");
    }
    assert_eq!(reached(3, 2), Err(MISSED), "three state the runtime");
    for (number, &worker) in (0..).zip(&one) {
        assert_eq!(reached(number, 1), Ok(worker), "the runtime 1, {number}");
    }
    for (number, &worker) in (0..).zip(&dialed) {
        assert_eq!(reached(number, 0), Ok(worker), "no demand, {number}");
    }

    store.gateway_veto(GATEWAY, two[1], Some(now + Duration::from_secs(60)));
    assert_eq!(reached(1, 2), Ok(two[2]), "behind the veto");
    assert_eq!(reached(2, 2), Err(MISSED), "two can be sent to");

    let wires = Some((ShedReason::NoEndpoints, "wires"));
    assert_eq!(reached(0, 3), Err(wires), "no worker states the runtime 3");
}

/// A row whose registration stated no runtime is read by the controller's number of its runtime
/// over its transport; a frame on that number counts those rows only, and one no row has is shed.
#[test]
fn a_frame_that_stays_on_a_wire_number_counts_the_rows_of_that_runtime_and_transport() {
    use super::{demanding, written_ready};
    use crate::{
        engine::DemandFacts,
        store::{Reachability, WorkerFacts},
        worker_host::wire_number,
    };

    let store = ring_store();
    let objects = holder(&store);
    let row = |name: &'static str, kind: &str, modes: WireModes, runtime: u32| {
        let key = format!("http://{name}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role: Role::Single,
            engine_kind: kind.to_owned(),
            wire_modes: modes,
            models: vec![PAIRED.to_owned()],
            dp_size: 1,
            max_running: Some(4),
            reachable_from: Reachability::Any,
            demand_facts: DemandFacts {
                runtime,
                ..DemandFacts::default()
            },
            ..WorkerFacts::default()
        };
        (name, written_ready(&store, &objects, facts))
    };
    let (grpc, http) = (WireModes::GRPC, WireModes::HTTP);
    let members = [
        row("w0", "vllm", grpc, 0),
        row("w1", "vllm", http, 0),
        row("w2", "vllm", grpc, 0),
        row("w3", "sglang", grpc, 0),
        row("w4", "vllm", grpc, 7),
    ];
    let order = list_order(&objects, Role::Single, &members);
    let of = |names: &[&str]| -> Vec<WorkerId> {
        let named = |id: &WorkerId| {
            let listed = |(name, member): &(&str, WorkerId)| member == id && names.contains(name);
            members.iter().any(listed)
        };
        order.iter().copied().filter(named).collect()
    };
    let now = Instant::now();
    let reached = |number: u32, runtime: u32| {
        let demands = proto::Demands {
            runtime,
            ..proto::Demands::default()
        };
        let frame = demanding(naming(frame_for(PAIRED, 1, 3), number), demands);
        reached_by(&served(&store, &objects, frame, GATEWAY, (now, now), None))
    };
    let over_grpc = wire_number("vllm", grpc);
    let held = of(&["w0", "w2"]);
    assert_eq!(held.len(), 2);
    for (number, &worker) in (0..).zip(&held) {
        assert_eq!(reached(number, over_grpc), Ok(worker), "{number}");
    }
    assert_eq!(reached(2, over_grpc), Err(MISSED), "two rows of that wire");
    let over_http = wire_number("vllm", http);
    assert_eq!(reached(0, over_http), Ok(of(&["w1"])[0]));
    assert_eq!(reached(1, over_http), Err(MISSED));
    let other = wire_number("sglang", grpc);
    assert_eq!(reached(0, other), Ok(of(&["w3"])[0]));
    assert_eq!(reached(0, 7), Ok(of(&["w4"])[0]), "its registration's");
    assert_eq!(reached(1, 7), Err(MISSED));
    let wires = Some((ShedReason::NoEndpoints, "wires"));
    assert_eq!(reached(0, wire_number("sglang", http)), Err(wires));
}

#[test]
fn a_frame_that_stands_alone_counts_by_what_its_phases_role_is_held_to() {
    use super::{demanding, stating_member};
    use crate::engine::DemandFacts;

    let store = ring_store();
    let objects = holder(&store);
    let stating = |name: &'static str, role, window: u32| {
        let stated = DemandFacts {
            window,
            ..DemandFacts::default()
        };
        let id = stating_member(&store, &objects, name, role, None, stated);
        (name, id)
    };
    let (prefill, decode) = (Role::Prefill, Role::Decode);
    let prefills = [
        stating("p0", prefill, 4_096),
        stating("p1", prefill, 16),
        stating("p2", prefill, 4_096),
    ];
    let decodes = [
        stating("d0", decode, 4_096),
        stating("d1", decode, 16),
        stating("d2", decode, 4_096),
    ];
    let ahead = list_order(&objects, prefill, &prefills);
    let behind = list_order(&objects, decode, &decodes);
    let wide = |order: &[WorkerId], narrow: WorkerId| -> Vec<WorkerId> {
        order.iter().copied().filter(|&id| id != narrow).collect()
    };
    let now = Instant::now();
    let reached = |phase: proto::Phase, number: u32, demands: proto::Demands| {
        let frame = demanding(naming(alone_at(1, phase), number), demands);
        reached_by(&served_alone(&store, &objects, frame, (GATEWAY, now), None))
    };
    let none = proto::Demands::default();
    let (at_prefill, at_decode) = (proto::Phase::Prefill, proto::Phase::Decode);

    let completion = proto::Demands {
        output_window: 8_192,
        ..none
    };
    for (number, &worker) in (0..).zip(&ahead) {
        let answer = reached(at_prefill, number, completion);
        assert_eq!(answer, Ok(worker), "no prefill's to hold, {number}");
    }
    let input = proto::Demands {
        input_window: 1_024,
        ..none
    };
    for (number, &worker) in (0..).zip(&wide(&ahead, prefills[1].1)) {
        let answer = reached(at_prefill, number, input);
        assert_eq!(answer, Ok(worker), "the input, {number}");
    }
    assert_eq!(reached(at_prefill, 2, input), Err(MISSED), "two hold it");

    let short = proto::Demands {
        output_window: 1_024,
        ..none
    };
    for (number, &worker) in (0..).zip(&wide(&behind, decodes[1].1)) {
        let answer = reached(at_decode, number, short);
        assert_eq!(answer, Ok(worker), "the completion, {number}");
    }
    assert_eq!(reached(at_decode, 2, short), Err(MISSED), "two hold it");
}

#[test]
fn the_number_passes_over_a_worker_that_takes_no_media_by_reference() {
    use super::{demanding, stating_member};
    use crate::engine::DemandFacts;

    let now = Instant::now();
    let none = proto::Demands::default();
    let by_reference = proto::Demands {
        references: proto::demands::References::Any.into(),
        ..none
    };
    for takes in [0_usize, 1] {
        let store = ring_store();
        let objects = holder(&store);
        let member = |name: &'static str, references| {
            let stated = DemandFacts {
                references,
                ..DemandFacts::default()
            };
            let id = stating_member(&store, &objects, name, Role::Single, None, stated);
            (name, id)
        };
        let members = [member("s0", takes == 0), member("s1", takes == 1)];
        let order = list_order(&objects, Role::Single, &members);
        let reached = |number: u32, demands: proto::Demands| {
            let frame = demanding(naming(frame_for(PAIRED, 1, 3), number), demands);
            reached_by(&served(&store, &objects, frame, GATEWAY, (now, now), None))
        };
        for (number, &worker) in (0..).zip(&order) {
            assert_eq!(reached(number, none), Ok(worker), "no demand, {number}");
        }
        let one = Ok(members[takes].1);
        assert_eq!(reached(0, by_reference), one, "worker {takes} takes it");
        assert_eq!(reached(1, by_reference), Err(MISSED), "one is counted");
    }
}

#[test]
fn reached_standing_matches_reached_for_single_and_dp_pools() {
    use smg_worker::{
        identity::basic::Worker, test_support::BasicWorkerBuilder, worker::WorkerStatus,
    };

    use crate::{
        document::{AppliedSpec, PolicySpec},
        engine::{
            in_process::named_worker::{reached, reached_standing},
            records::{DecisionClock, PoolRecords},
            view::HardExclusions,
        },
    };

    let spec = AppliedSpec::validate(&PolicySpec::preset("round_robin").expect("preset"))
        .expect("valid spec");
    let clock = DecisionClock::new();

    // Single-rank pool: verify all combinations of counted, stalled, and hard place exclusions.
    let workers: Vec<Arc<dyn Worker>> = (0..16)
        .map(|i| {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(format!("http://named-stand-{i}:8000"))
                    .status(WorkerStatus::Ready)
                    .build(),
            );
            w
        })
        .collect();
    let records = PoolRecords::new(&workers, &spec, &clock);

    let counted_cases: [Option<&[u32]>; 3] = [None, Some(&[1, 3, 5, 7, 9, 11]), Some(&[2, 4, 99])];
    let stalled_cases: [&[u32]; 3] = [
        &[],
        &[1, 7],
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    ];
    let excluded_cases: [&[u32]; 3] = [&[], &[3, 7, 15], &[1, 2, 4, 5, 9, 11]];
    let numbers = [
        None,
        Some(0),
        Some(1),
        Some(2),
        Some(5),
        Some(15),
        Some(10_000),
    ];

    for counted in counted_cases {
        for stalled in stalled_cases {
            for excluded in excluded_cases {
                let hard = HardExclusions {
                    places: excluded,
                    ..HardExclusions::default()
                };
                for number in numbers {
                    let expected = {
                        let mut may = counted.map(|p| p.iter().copied().peekable());
                        let mut st = stalled.iter().copied().peekable();
                        let mut ex = excluded.iter().copied().peekable();
                        reached(&workers, number, |place, worker| {
                            let taken = may.as_mut().is_none_or(|m| m.next_if_eq(&place).is_some());
                            let is_stalled = st.next_if_eq(&place).is_some();
                            let is_excluded = ex.next_if_eq(&place).is_some();
                            taken && !is_stalled && !is_excluded && worker.is_available()
                        })
                    };
                    let got = reached_standing(&records, counted, number, stalled, Some(&hard));
                    assert_eq!(
                        got, expected,
                        "counted={counted:?} stalled={stalled:?} excluded={excluded:?} number={number:?}"
                    );
                }
            }
        }
    }

    // Multi-rank DP pools: binary-search and fallback paths must match `reached` without expanding ranks.
    use std::cell::Cell;

    use rustc_hash::FxHashMap;

    use crate::{
        engine::{
            in_process::named_worker::{
                reached_standing_with_hint, Reached, STANDING_ENGINE_READS, STANDING_RANK_READS,
            },
            view::{EngineIndex, ProjectedEngines, PROJECTED_ENGINES_BUILDS},
        },
        policies::round_robin::RoundRobin,
        service::controller::gateway_places::StalledEngineLookup,
    };
    for dp_size in [4usize, 32, 128] {
        let mut dp_workers: Vec<Arc<dyn Worker>> = Vec::new();
        for group in 0..3usize {
            let base = format!("http://named-dp-{dp_size}-g{group}:8000");
            for rank in 0..dp_size {
                let w: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::new(base.clone())
                        .dp_config(rank, dp_size)
                        .status(WorkerStatus::Ready)
                        .build(),
                );
                dp_workers.push(w);
            }
        }
        let dp_records = PoolRecords::new(&dp_workers, &spec, &clock);
        let place_engines = dp_records.place_engines();
        let every_even: Vec<u32> = (0..dp_workers.len() as u32).step_by(2).collect();
        let large_stalled: Vec<u32> = (0..dp_workers.len() as u32).step_by(2).collect();
        type Case<'a> = (Option<&'a [u32]>, &'a [u32], &'a [u32], &'a [u32]);
        let cases: [Case<'_>; 7] = [
            (None, &[], &[], &[]),
            (None, &large_stalled, &[1], &[]),
            (None, &[], &[], &[0]),
            (None, &[0, dp_size as u32], &[dp_size as u32 + 1], &[0, 2]),
            (Some(&every_even), &[], &[4], &[1]),
            (Some(&every_even), &[0, 2], &[4], &[1]),
            (None, &large_stalled, &[1], &[0]),
        ];
        for (counted, stalled, places, engines) in cases {
            let hard = HardExclusions {
                places,
                engines,
                ..HardExclusions::default()
            };
            let all_stalled_in_counted =
                counted.is_some_and(|p| stalled.iter().all(|s| p.binary_search(s).is_ok()));
            for number in [None, Some(0), Some(1), Some(dp_size as u32), Some(10_000)] {
                let expected = {
                    let mut may = counted.map(|p| p.iter().copied().peekable());
                    let mut st = stalled.iter().copied().peekable();
                    reached(&dp_workers, number, |place, worker| {
                        let taken = may.as_mut().is_none_or(|m| m.next_if_eq(&place).is_some());
                        let is_stalled = st.next_if_eq(&place).is_some();
                        let eng = place_engines.get(place as usize).copied().unwrap_or(place);
                        taken && !is_stalled && hard.admits(place, eng) && worker.is_available()
                    })
                };
                let got = reached_standing(&dp_records, counted, number, stalled, Some(&hard));
                assert_eq!(
                    got, expected,
                    "dp_size={dp_size} counted={} stalled_len={} places={places:?} engines={engines:?} number={number:?}",
                    counted.is_some(),
                    stalled.len(),
                );
                if all_stalled_in_counted {
                    let fixed = dp_records.fixed();
                    let proj_eng = counted.map(|p| {
                        ProjectedEngines::build(p, place_engines, |pos| {
                            RoundRobin::name_of(&fixed[pos as usize])
                        })
                    });
                    let mut stalled_eng: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
                    for &s in stalled {
                        let eng = place_engines[s as usize];
                        stalled_eng.entry(eng).or_default().push(s);
                    }
                    STANDING_RANK_READS.with(|r| r.set(0));
                    let got_hint = reached_standing_with_hint(
                        &dp_records,
                        counted,
                        proj_eng.as_ref().map(EngineIndex::Single),
                        number,
                        stalled,
                        Some(StalledEngineLookup::Sorted(&stalled_eng)),
                        Some(&hard),
                        true,
                    );
                    assert_eq!(
                        got_hint, expected,
                        "hint=true dp_size={dp_size} stalled_len={} places={places:?} engines={engines:?} number={number:?}",
                        stalled.len(),
                    );
                    assert_eq!(
                        STANDING_RANK_READS.with(Cell::get),
                        0,
                        "indexed DP standing lookup must not walk engine ranks (dp_size={dp_size})"
                    );
                }
            }
        }
        // Whole-pool and projected DP lookup with large stalled sets do zero rank/engine scans.
        let fixed = dp_records.fixed();
        let proj_eng = ProjectedEngines::build(&every_even, place_engines, |pos| {
            RoundRobin::name_of(&fixed[pos as usize])
        });
        let mut whole_stalled_eng: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut proj_stalled_eng: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let proj_stalled: Vec<u32> = every_even.iter().copied().step_by(2).collect();
        for &s in &large_stalled {
            whole_stalled_eng
                .entry(place_engines[s as usize])
                .or_default()
                .push(s);
        }
        for &s in &proj_stalled {
            proj_stalled_eng
                .entry(place_engines[s as usize])
                .or_default()
                .push(s);
        }
        STANDING_ENGINE_READS.with(|r| r.set(0));
        STANDING_RANK_READS.with(|r| r.set(0));
        let whole_dp = reached_standing_with_hint(
            &dp_records,
            None,
            None,
            Some(0),
            &large_stalled,
            Some(StalledEngineLookup::Sorted(&whole_stalled_eng)),
            Some(&HardExclusions {
                engines: &[0],
                ..HardExclusions::default()
            }),
            true,
        );
        assert_eq!(whole_dp, Reached::Place(dp_size as u32 + 1));
        assert_eq!(STANDING_ENGINE_READS.with(Cell::get), 0);
        assert_eq!(STANDING_RANK_READS.with(Cell::get), 0);

        STANDING_ENGINE_READS.with(|r| r.set(0));
        STANDING_RANK_READS.with(|r| r.set(0));
        let proj_dp = reached_standing_with_hint(
            &dp_records,
            Some(&every_even),
            Some(EngineIndex::Single(&proj_eng)),
            Some(0),
            &proj_stalled,
            Some(StalledEngineLookup::Sorted(&proj_stalled_eng)),
            Some(&HardExclusions {
                engines: &[0],
                ..HardExclusions::default()
            }),
            true,
        );
        assert_eq!(proj_dp, Reached::Place(dp_size as u32 + 2));
        assert_eq!(STANDING_ENGINE_READS.with(Cell::get), 0);
        assert_eq!(STANDING_RANK_READS.with(Cell::get), 0);
    }

    // Cold multi-kind DP demand cuts compose published per-kind indexes without rebuilding
    // ProjectedEngines on plain named or hard-excluded named/RR requests.
    {
        use crate::engine::{
            demands::{DemandFacts, Demands},
            records::EXCLUDED_RANK_READS,
            view::FixedFacts,
        };
        for dp_size in [8usize, 32, 128] {
            let mut workers: Vec<Arc<dyn Worker>> = Vec::with_capacity(dp_size * 3);
            let mut fixed_facts = Vec::with_capacity(dp_size * 3);
            for group in 0..3usize {
                let base = format!("http://named-mk-{dp_size}-g{group}:8000");
                for rank in 0..dp_size {
                    workers.push(Arc::new(
                        BasicWorkerBuilder::new(base.clone())
                            .dp_config(rank, dp_size)
                            .status(WorkerStatus::Ready)
                            .build(),
                    ));
                    // Three distinct demand kinds: ranks % 3 == 0 (1024), 1 (2048), 2 (128).
                    let window = match rank % 3 {
                        0 => 1024,
                        1 => 2048,
                        _ => 128,
                    };
                    fixed_facts.push(FixedFacts {
                        demands: DemandFacts {
                            window,
                            ..DemandFacts::default()
                        },
                        ..FixedFacts::default()
                    });
                }
            }
            let mut fact_iter = fixed_facts.into_iter();
            let mk_records = PoolRecords::with_fixed_facts(&workers, &spec, &clock, |_| {
                fact_iter.next().expect("fact")
            });
            let all_met_demands = Demands {
                input_window: 64,
                ..Demands::default()
            };
            // All-qualifying multi-kind demands short-circuit cleanly with no allocation or cut.
            let (all_unmet, all_cut) = mk_records.held_to_cached(all_met_demands);
            assert!(all_unmet.is_none());
            assert!(all_cut.is_none());

            let multi_demands = Demands {
                input_window: 512,
                ..Demands::default()
            };
            PROJECTED_ENGINES_BUILDS.with(|n| n.set(0));
            let (unmet_plain, cut_plain) = mk_records.held_to_cached(multi_demands);
            assert!(unmet_plain.is_some());
            let (plain_places, _, _) = cut_plain.expect("cached cut for plain named");
            assert_eq!(
                PROJECTED_ENGINES_BUILDS.with(Cell::get),
                0,
                "plain multi-kind demand cut must not build ProjectedEngines (dp_size={dp_size})"
            );
            // Second call reuses the exact same cached Arc slice without reallocating.
            let (_, cut_plain_again) = mk_records.held_to_cached(multi_demands);
            let (plain_places_again, _, _) = cut_plain_again.expect("reused cached cut");
            assert_eq!(plain_places.as_ptr(), plain_places_again.as_ptr());

            PROJECTED_ENGINES_BUILDS.with(|n| n.set(0));
            EXCLUDED_RANK_READS.with(|r| r.set(0));
            STANDING_RANK_READS.with(|r| r.set(0));
            STANDING_ENGINE_READS.with(|r| r.set(0));
            let (unmet, cut) = mk_records.held_to_cached(multi_demands);
            assert!(unmet.is_some());
            let (places, digest, engines) = cut.expect("multi-kind cut");
            assert!(digest.is_some());
            assert!(engines.is_some());
            let _excl = mk_records.excluded_digest(Some(places.as_ref()), engines, &[], &[0]);
            let got = reached_standing_with_hint(
                &mk_records,
                Some(places.as_ref()),
                engines,
                Some(0),
                &[],
                None,
                Some(&HardExclusions {
                    engines: &[0],
                    ..HardExclusions::default()
                }),
                true,
            );
            assert_eq!(got, Reached::Place(dp_size as u32));
            assert_eq!(PROJECTED_ENGINES_BUILDS.with(Cell::get), 0);
            assert_eq!(EXCLUDED_RANK_READS.with(Cell::get), 0);
            assert_eq!(STANDING_RANK_READS.with(Cell::get), 0);
            assert_eq!(STANDING_ENGINE_READS.with(Cell::get), 0);
        }
    }

    // Bounded metadata reads as pool grows: >32 stalls and projected off-projection engine exclusions.
    for size in [64usize, 256, 1024] {
        let mut fleet: Vec<Arc<dyn Worker>> = Vec::with_capacity(size);
        for i in 0..size {
            fleet.push(Arc::new(
                BasicWorkerBuilder::new(format!("http://named-scale-{size}-{i:04}:8000"))
                    .status(WorkerStatus::Ready)
                    .build(),
            ));
        }
        let fleet_records = PoolRecords::new(&fleet, &spec, &clock);
        let many_stalled: Vec<u32> = (0..size as u32).step_by(2).collect();
        let last_ordinal = (size / 2 - 2) as u32;
        STANDING_ENGINE_READS.with(|r| r.set(0));
        let whole_got = reached_standing_with_hint(
            &fleet_records,
            None,
            None,
            Some(last_ordinal),
            &many_stalled,
            None,
            Some(&HardExclusions {
                engines: &[1],
                ..HardExclusions::default()
            }),
            true,
        );
        assert_eq!(whole_got, Reached::Place((size - 1) as u32));
        assert_eq!(
            STANDING_ENGINE_READS.with(Cell::get),
            0,
            "whole-pool standing named lookup with >32 stalls must not scan place_engines (size={size})"
        );

        let proj: Vec<u32> = (0..(size - 1) as u32).collect();
        let proj_stalled: Vec<u32> = (0..(size - 2) as u32).step_by(2).collect();
        STANDING_ENGINE_READS.with(|r| r.set(0));
        let proj_got = reached_standing_with_hint(
            &fleet_records,
            Some(&proj),
            None,
            Some((proj.len() - proj_stalled.len() - 1) as u32),
            &proj_stalled,
            None,
            Some(&HardExclusions {
                engines: &[(size - 1) as u32],
                ..HardExclusions::default()
            }),
            true,
        );
        assert_eq!(proj_got, Reached::Place((size - 2) as u32));
        assert_eq!(
            STANDING_ENGINE_READS.with(Cell::get),
            0,
            "projected standing named lookup with off-projection engine exclusion must not scan place_engines (size={size})"
        );
    }
}
