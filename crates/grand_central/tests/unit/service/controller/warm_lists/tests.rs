use std::{
    future::Future,
    pin::pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    task::{Context, Waker},
    thread,
    time::{Duration, Instant},
};

use openai_protocol::model_card::ModelCard;
use smg_worker::{
    health::overload::OverloadThresholds,
    load::state::LoadSnapshot,
    registry::{Generation, WorkerRegistry},
    test_support::ready_worker,
    worker::WorkerStatus as ObjectStatus,
    UNKNOWN_MODEL_ID,
};
use tokio::{sync::watch, task::JoinSet, time::timeout};

use super::{warm_generation, ListWarmer, MAX_BATCH_EVENTS};
use crate::{
    document::{
        operator::{test_support::stock, Format},
        spec::{AppliedSpec, PolicySpec},
    },
    engine::{
        decision::{Decision, Target},
        in_process::take_made_of_calls,
        view::{Role, Session, WireModes, WorkerId},
    },
    policies::consistent_hashing::LentRing,
    service::{
        controller::{
            decision_slots::{
                tests::{
                    encode::{encode_plan, frame_of, member_of, ENCODED, PUSHING},
                    frame_for, holder, preset, ready, settled, taken_at, written_ready, GATEWAY,
                    MODEL,
                },
                Part,
            },
            frame_decision::{decide, decide_decode, decide_encode, decide_pair, FrameBuffers},
            policy::generations::Generations,
            replication::standby::Lag,
            wire::{self, Checked},
            Controller,
        },
        proto,
    },
    stages::registry::StageRegistry,
    store::{memory::HeldPair, MemoryStore, WorkerFacts},
    worker_host::{Members, Objects},
};

const OTHER_MODEL: &str = "model-b";

const POWER_OF_TWO_YAML: &str = "\
apiVersion: smg.policy/v1
profiles:
  p2c:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: power-of-two
bindings:
  - match: { model: \"*\" }
    profile: p2c
";

const LEAST_LOAD_YAML: &str = "\
apiVersion: smg.policy/v1
profiles:
  ll:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: best
bindings:
  - match: { model: \"*\" }
    profile: ll
";

const OVERLOAD_OFF_YAML: &str = "\
apiVersion: smg.policy/v1
profiles:
  p2c:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: power-of-two
bindings:
  - match: { model: \"*\" }
    profile: p2c
    overload:
      enabled: false
";

const NAMED_OVERRIDE_YAML: &str = "\
apiVersion: smg.policy/v1
profiles:
  first:
    filter: [healthy]
    pick: passthrough
  turns:
    filter: [healthy]
    pick: round-robin
bindings:
  - match: { model: \"*\" }
    profile: first
    override: allowed
";

const CONSISTENT_HASHING_YAML: &str = "\
apiVersion: smg.policy/v1
view:
  routing_key:
    sources:
      - header: x-smg-routing-key
profiles:
  consistent_hashing:
    filter: [healthy, not-overloaded, not-tried]
    score:
      - consistent-hash:
          session_key_keeps_overloaded_owner: true
    pick: best
bindings:
  - match: { model: \"*\" }
    profile: consistent_hashing
";

const OVERLOAD_START: OverloadThresholds = OverloadThresholds {
    waiting_requests: Some(8),
    token_usage: Some(0.8),
};

fn model_gen(objects: &Objects<Members>, model: &str) -> Arc<Members> {
    objects
        .registry()
        .model_generation(model)
        .expect("the model has a published generation")
}

fn decide_single(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
    now: Instant,
) -> Decision {
    let request = Checked::new(frame).expect("valid frame");
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let mut buffers = FrameBuffers::default();
    let loads = Arc::new(LoadSnapshot::default());
    let own = Part::default();
    store
        .deciding(|world| decide(store, world, objects, &taken, &mut buffers, &loads, &own))
        .expect("engine decides")
        .0
}

fn first_target(decision: &Decision) -> Option<WorkerId> {
    decision
        .pick()?
        .targets
        .first()
        .map(|target: &Target| target.id)
}

fn pair_spec() -> AppliedSpec {
    let text = r#"{
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "side": { "filter": ["healthy"], "pick": "passthrough" }
        },
        "bindings": [
            { "plan": "pd-pair", "profile": { "prefill": "side", "decode": "side" } }
        ]
    }"#;
    let document: PolicySpec = serde_json::from_str(text).expect("valid pair spec");
    let digest = document.digest().expect("spec digests");
    AppliedSpec::validate_digested(&document, digest, &StageRegistry::builtin(), &[])
        .expect("pair spec validates")
}

fn pair_frame(model: &str, id: u8) -> proto::DecideRequest {
    let mut frame = frame_for(model, id, u64::from(id));
    frame.facts.as_mut().expect("frame has facts").phase = proto::Phase::Prefill.into();
    frame
}

fn decode_frame(model: &str, id: u8) -> proto::DecideRequest {
    let mut frame = frame_for(model, id, u64::from(id));
    frame.facts.as_mut().expect("frame has facts").phase = proto::Phase::Decode.into();
    frame
}

fn decide_pd(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
    now: Instant,
) -> (Decision, u64) {
    let request = Checked::new(frame).expect("valid pair frame");
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let mut buffers = FrameBuffers::default();
    let loads = Arc::new(LoadSnapshot::default());
    let own = Part::default();
    let (decision, _) = store
        .deciding(|world| decide_pair(store, world, objects, &taken, &mut buffers, &loads, &own))
        .expect("engine decides pair");
    let prefill = first_target(&decision).expect("pair picks a prefill");
    let prefill_row = objects
        .read_row(prefill)
        .expect("prefill row exists")
        .revision
        .saturating_add(1);
    (decision, prefill_row)
}

fn decide_epd(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: proto::DecideRequest,
    now: Instant,
) -> (Decision, Option<proto::EncodePlaced>) {
    let request = Checked::new(frame).expect("valid encode frame");
    let mut buffers = FrameBuffers::default();
    let loads = Arc::new(LoadSnapshot::default());
    let own = Part::default();
    let decision = {
        let taken = taken_at(&request, GATEWAY, (now, now), None);
        store
            .deciding(|world| {
                decide_encode(store, world, objects, &taken, &mut buffers, &loads, &own)
            })
            .expect("engine decides encode")
            .0
    };
    let (id, placed) = buffers.answered(request, &decision);
    let answer = wire::decided(id, 1, &decision, None, placed, None, None);
    (decision, answer.encode)
}

fn stating_controller() -> (Arc<MemoryStore>, Arc<Objects<Members>>, Generations) {
    let store = Arc::new(MemoryStore::new());
    let objects = Arc::new(
        Objects::new(Arc::new(WorkerRegistry::new())).with_overload_thresholds(OVERLOAD_START),
    );
    let catalog = Arc::new(Controller::served_catalog(StageRegistry::builtin()));
    let lag = Lag::new(Duration::ZERO).1;
    let door = Generations::stating(
        Arc::clone(&store),
        catalog,
        Arc::clone(&objects),
        None,
        lag,
        None,
    );
    (store, objects, door)
}

fn write_models(
    store: &MemoryStore,
    objects: &Objects<Members>,
    key: &str,
    incarnation: u64,
    models: Vec<String>,
) -> WorkerId {
    written_ready(
        store,
        objects,
        WorkerFacts {
            key: key.to_owned(),
            engine: key.to_owned(),
            incarnation,
            role: Role::Single,
            wire_modes: WireModes::GRPC,
            models,
            dp_size: 1,
            max_running: Some(4),
            ..WorkerFacts::default()
        },
    )
}

#[test]
fn membership_update_and_warm_pass_prefill_single_list_cell_before_first_decision() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(preset("power_of_two", 1))
        .expect("spec applies");
    let mut warmer = ListWarmer::new(Arc::clone(&store), Arc::clone(&objects));

    let mut ids = Vec::new();
    for i in 0..8 {
        let id = write_models(
            &store,
            &objects,
            &format!("http://s{i}:8000"),
            1,
            vec![MODEL.to_owned(), OTHER_MODEL.to_owned()],
        );
        ids.push(id);
    }
    assert!(warmer.drain(), "registry channel remains open");

    let gen_m = model_gen(&objects, MODEL);
    let world = store.snapshot();
    assert!(
        world
            .front()
            .members_kept(objects.lent(&gen_m, Role::Single))
            .is_some(),
        "Single ListCell must be pre-filled before the first decision"
    );
    for empty_role in [Role::Prefill, Role::Decode, Role::Encode] {
        assert!(
            world
                .front()
                .members_kept(objects.lent(&gen_m, empty_role))
                .is_none(),
            "empty role {empty_role:?} must not allocate a ListCell entry"
        );
    }
    assert!(
        objects
            .registry()
            .global_generation()
            .lent_if_cut(Role::Single)
            .is_none(),
        "tagged-only fleet must keep global generation lazy"
    );

    let now = Instant::now();
    let _ = take_made_of_calls();
    let decision = decide_single(&store, &objects, frame_for(MODEL, 1, 42), now);
    assert_eq!(
        take_made_of_calls(),
        0,
        "first decision after warm pass must perform zero made_of / PoolRecords builds"
    );
    let picked = first_target(&decision).expect("decision picks a worker");
    assert!(ids.contains(&picked));

    // Parity against a cold unwarmed ListCell over the exact same cut and worker order.
    objects.registry().publish_again();
    let _ = take_made_of_calls();
    let cold_decision = decide_single(&store, &objects, frame_for(MODEL, 1, 42), now);
    assert_eq!(take_made_of_calls(), 1, "cold cell builds lazily once");
    assert_eq!(
        first_target(&decision),
        first_target(&cold_decision),
        "warmed and cold Single decisions must pick identically"
    );

    // Replace s0 dropping OTHER_MODEL: both kept and dropped model generations are warmed,
    // and the retired generation is not retained by the warmer.
    let retired = Arc::downgrade(&gen_m);
    drop(gen_m);
    write_models(
        &store,
        &objects,
        "http://s0:8000",
        2,
        vec![MODEL.to_owned()],
    );
    assert!(warmer.drain());
    assert!(
        retired.upgrade().is_none(),
        "warmer must not retain retired Members generations"
    );
    for model in [MODEL, OTHER_MODEL] {
        let _ = take_made_of_calls();
        let d = decide_single(&store, &objects, frame_for(model, 2, 7), now);
        assert_eq!(
            take_made_of_calls(),
            0,
            "first decision on {model} after replace + warm must not call made_of"
        );
        assert!(first_target(&d).is_some());
    }

    // Remove s1 and verify removal warms the resulting generation.
    let s1 = objects.read_row_under("http://s1:8000").expect("s1 stands");
    objects
        .remove(&store, s1.id, s1.revision)
        .expect("remove succeeds");
    assert!(warmer.drain());
    let _ = take_made_of_calls();
    let after_remove = decide_single(&store, &objects, frame_for(MODEL, 3, 9), now);
    assert_eq!(
        take_made_of_calls(),
        0,
        "first decision after removal + warm must not call made_of"
    );
    assert!(first_target(&after_remove).is_some());

    // Status-only events must warm nothing even when standing cells are cold.
    objects.registry().publish_again();
    let obj_id = objects
        .registry()
        .get_id_by_url("http://s2:8000")
        .expect("s2 registered");
    assert!(objects
        .registry()
        .transition_status(&obj_id, ObjectStatus::NotReady)
        .is_some());
    let _ = take_made_of_calls();
    assert!(warmer.drain());
    assert_eq!(
        take_made_of_calls(),
        0,
        "StatusChanged must perform zero made_of work"
    );
    let cold_model = model_gen(&objects, MODEL);
    let lent = objects.lent(&cold_model, Role::Single);
    assert!(
        store.snapshot().front().members_kept(lent).is_none(),
        "StatusChanged warms nothing"
    );
}

#[test]
fn decision_racing_ahead_of_warming_falls_back_lazily_and_warmer_reuses_it() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(preset("power_of_two", 1))
        .expect("spec applies");
    let mut warmer = ListWarmer::new(Arc::clone(&store), Arc::clone(&objects));

    for i in 0..4 {
        ready(
            &store,
            &objects,
            &format!("race{i}"),
            MODEL,
            Role::Single,
            WireModes::GRPC,
        );
    }

    let generation = model_gen(&objects, MODEL);
    let lent = objects.lent(&generation, Role::Single);
    assert!(
        store.snapshot().front().members_kept(lent).is_none(),
        "before warm pass runs, ListCell must still be empty"
    );

    let now = Instant::now();
    let _ = take_made_of_calls();
    let decision = decide_single(&store, &objects, frame_for(MODEL, 1, 13), now);
    assert_eq!(
        take_made_of_calls(),
        1,
        "racing decision falls back to lazy made_of once"
    );
    assert!(first_target(&decision).is_some());
    assert!(
        store.snapshot().front().members_kept(lent).is_some(),
        "lazy fallback populates ListCell head"
    );

    let _ = take_made_of_calls();
    assert!(warmer.drain());
    assert_eq!(
        take_made_of_calls(),
        0,
        "subsequent warm pass reuses lazily filled cell without rebuilding"
    );

    // Stray worker registered directly on WorkerRegistry outside Objects stays uncut on drain
    // and still falls back cleanly on decision.
    assert!(objects
        .registry()
        .register(ready_worker("http://stray:8000", MODEL))
        .is_some());
    let stray_gen = model_gen(&objects, MODEL);
    let _ = take_made_of_calls();
    assert!(warmer.drain());
    assert_eq!(
        take_made_of_calls(),
        0,
        "warmer must not scan uncut stray generations"
    );
    assert_eq!(objects.unstated(), 0, "stray generation stays uncut");
    let stray_decision = decide_single(&store, &objects, frame_for(MODEL, 2, 17), now);
    assert_eq!(
        take_made_of_calls(),
        1,
        "stray generation falls back lazily on decision"
    );
    assert!(first_target(&stray_decision).is_some());
    assert_eq!(stray_gen.members().len(), 5);
}

#[test]
fn pd_and_epd_roles_prefill_cells_and_preserve_decision_parity() {
    let now = Instant::now();

    // PD (Prefill + Decode) parity.
    let warm_store = Arc::new(MemoryStore::new());
    let warm_objects = holder(&warm_store);
    warm_store.apply(pair_spec()).expect("warm pair spec");
    let mut pd_warmer = ListWarmer::new(Arc::clone(&warm_store), Arc::clone(&warm_objects));

    for i in 0..3 {
        ready(
            &warm_store,
            &warm_objects,
            &format!("p{i}"),
            MODEL,
            Role::Prefill,
            WireModes::GRPC,
        );
        ready(
            &warm_store,
            &warm_objects,
            &format!("d{i}"),
            MODEL,
            Role::Decode,
            WireModes::GRPC,
        );
    }
    assert!(pd_warmer.drain());

    let pd_gen = model_gen(&warm_objects, MODEL);
    let pd_world = warm_store.snapshot();
    for role in [Role::Prefill, Role::Decode] {
        assert!(
            pd_world
                .front()
                .members_kept(warm_objects.lent(&pd_gen, role))
                .is_some(),
            "PD role {role:?} must be pre-filled"
        );
    }
    for empty_role in [Role::Single, Role::Encode] {
        assert!(
            pd_world
                .front()
                .members_kept(warm_objects.lent(&pd_gen, empty_role))
                .is_none(),
            "unused PD role {empty_role:?} must stay empty"
        );
    }

    let _ = take_made_of_calls();
    let (warm_pd, prefill_row) = decide_pd(&warm_store, &warm_objects, pair_frame(MODEL, 1), now);
    assert_eq!(
        take_made_of_calls(),
        0,
        "first PD decide_pair after warm must perform zero made_of builds"
    );

    // Follow-up decide_decode also hits already-filled Decode and Prefill cells.
    let prefill_id = first_target(&warm_pd).expect("prefill picked");
    let held_pair = HeldPair {
        prefill: prefill_id,
        decode: None,
        claimed: (Session::NONE, WorkerId(0)),
        issued_micros: 0,
        untold: false,
        canary: false,
        named: false,
        prefill_row,
        held_tokens: 0,
    };
    let req = Checked::new(decode_frame(MODEL, 2)).expect("valid decode frame");
    let taken = taken_at(&req, GATEWAY, (now, now), None);
    let mut buffers = FrameBuffers::default();
    let loads = Arc::new(LoadSnapshot::default());
    let own = Part::default();
    let _ = take_made_of_calls();
    let (decoded, _) = warm_store
        .deciding(|world| {
            decide_decode(
                &warm_store,
                world,
                &warm_objects,
                &taken,
                held_pair,
                &mut buffers,
                &loads,
                &own,
            )
        })
        .expect("decide_decode succeeds");
    assert_eq!(
        take_made_of_calls(),
        0,
        "decide_decode after warm must perform zero made_of builds"
    );
    assert!(decoded.pick().is_some());

    // Rotate to empty cells over the exact same cut to verify cold PD lazy parity.
    warm_objects.registry().publish_again();
    let _ = take_made_of_calls();
    let (cold_pd, _) = decide_pd(&warm_store, &warm_objects, pair_frame(MODEL, 1), now);
    assert_eq!(take_made_of_calls(), 2, "cold PD builds prefill and decode");
    assert_eq!(
        warm_pd.pick().map(|p| &p.targets),
        cold_pd.pick().map(|p| &p.targets),
        "warmed and cold PD pair decisions must match"
    );

    // EPD (Encode + Prefill + Decode) parity.
    let epd_warm_store = Arc::new(MemoryStore::new());
    let epd_warm_objects = holder(&epd_warm_store);
    epd_warm_store.apply(encode_plan()).expect("warm epd spec");
    let mut epd_warmer =
        ListWarmer::new(Arc::clone(&epd_warm_store), Arc::clone(&epd_warm_objects));

    for i in 0..2 {
        member_of(
            &epd_warm_store,
            &epd_warm_objects,
            ENCODED,
            &format!("e{i}"),
            Role::Encode,
            PUSHING,
        );
        member_of(
            &epd_warm_store,
            &epd_warm_objects,
            ENCODED,
            &format!("p{i}"),
            Role::Prefill,
            PUSHING,
        );
        member_of(
            &epd_warm_store,
            &epd_warm_objects,
            ENCODED,
            &format!("d{i}"),
            Role::Decode,
            PUSHING,
        );
    }
    assert!(epd_warmer.drain());

    let epd_gen = model_gen(&epd_warm_objects, ENCODED);
    let epd_world = epd_warm_store.snapshot();
    for role in [Role::Encode, Role::Prefill, Role::Decode] {
        assert!(
            epd_world
                .front()
                .members_kept(epd_warm_objects.lent(&epd_gen, role))
                .is_some(),
            "EPD role {role:?} must be pre-filled"
        );
    }
    assert!(
        epd_world
            .front()
            .members_kept(epd_warm_objects.lent(&epd_gen, Role::Single))
            .is_none(),
        "unused Single role in EPD pool must stay empty"
    );

    let frame_a = frame_of(ENCODED, 1, 2, WireModes::NONE, None);
    let frame_b = frame_of(ENCODED, 1, 2, WireModes::NONE, None);
    let _ = take_made_of_calls();
    let (warm_epd, warm_placed) = decide_epd(&epd_warm_store, &epd_warm_objects, frame_a, now);
    assert_eq!(
        take_made_of_calls(),
        0,
        "first EPD decide_encode after warm must perform zero made_of builds"
    );
    epd_warm_objects.registry().publish_again();
    let _ = take_made_of_calls();
    let (cold_epd, cold_placed) = decide_epd(&epd_warm_store, &epd_warm_objects, frame_b, now);
    assert_eq!(
        take_made_of_calls(),
        3,
        "cold EPD builds encode, prefill and decode"
    );
    assert_eq!(
        warm_epd.pick().map(|p| &p.targets),
        cold_epd.pick().map(|p| &p.targets),
        "warmed and cold EPD pair targets must match"
    );
    assert_eq!(
        warm_placed, cold_placed,
        "warmed and cold EPD encoders must match"
    );
}

#[test]
fn spec_reloads_and_standby_follow_prefill_rotated_list_cells_with_parity() {
    let (store, objects, door) = stating_controller();
    for i in 0..4 {
        ready(
            &store,
            &objects,
            &format!("r{i}"),
            MODEL,
            Role::Single,
            WireModes::GRPC,
        );
    }
    let now = Instant::now();

    // Spec 1: initial apply warms standing workers.
    door.apply(POWER_OF_TWO_YAML.as_bytes().to_vec(), Format::Yaml)
        .expect("gen 1 applies");
    let gen1 = model_gen(&objects, MODEL);
    assert!(
        store
            .snapshot()
            .front()
            .members_kept(objects.lent(&gen1, Role::Single))
            .is_some(),
        "initial spec apply must pre-fill ListCell"
    );
    let _ = take_made_of_calls();
    let d1 = decide_single(&store, &objects, frame_for(MODEL, 1, 1), now);
    assert_eq!(take_made_of_calls(), 0, "gen 1 first decision zero made_of");
    assert!(first_target(&d1).is_some());

    // Spec 2: policy-only reload rotates ListCell via publish_again and pre-fills it.
    door.apply(LEAST_LOAD_YAML.as_bytes().to_vec(), Format::Yaml)
        .expect("gen 2 applies");
    let gen2 = model_gen(&objects, MODEL);
    assert!(
        !Arc::ptr_eq(&gen1, &gen2),
        "publish_again rotated generation"
    );
    assert!(
        store
            .snapshot()
            .front()
            .members_kept(objects.lent(&gen2, Role::Single))
            .is_some(),
        "policy-only reload must pre-fill rotated ListCell"
    );
    let _ = take_made_of_calls();
    let d2 = decide_single(&store, &objects, frame_for(MODEL, 2, 2), now);
    assert_eq!(take_made_of_calls(), 0, "gen 2 first decision zero made_of");
    assert!(first_target(&d2).is_some());

    // Spec 3: overload-switch flip rebuilds objects, rotates cells and pre-fills them.
    door.apply(OVERLOAD_OFF_YAML.as_bytes().to_vec(), Format::Yaml)
        .expect("gen 3 applies");
    let gen3 = model_gen(&objects, MODEL);
    assert!(
        store
            .snapshot()
            .front()
            .members_kept(objects.lent(&gen3, Role::Single))
            .is_some(),
        "overload-switch reload must pre-fill rebuilt ListCell"
    );
    let _ = take_made_of_calls();
    let d3 = decide_single(&store, &objects, frame_for(MODEL, 3, 3), now);
    assert_eq!(take_made_of_calls(), 0, "gen 3 first decision zero made_of");
    assert!(first_target(&d3).is_some());

    // Standby following leader's generation also pre-fills its own rotated cells.
    let (standby_store, standby_objects, standby) = stating_controller();
    for i in 0..4 {
        ready(
            &standby_store,
            &standby_objects,
            &format!("r{i}"),
            MODEL,
            Role::Single,
            WireModes::GRPC,
        );
    }
    let event = door.standing_sent();
    standby
        .following(&event)
        .expect("standby accepts generation")
        .land(None)
        .expect("standby lands generation");
    let standby_gen = model_gen(&standby_objects, MODEL);
    assert!(
        standby_store
            .snapshot()
            .front()
            .members_kept(standby_objects.lent(&standby_gen, Role::Single))
            .is_some(),
        "standby follow must pre-fill ListCell"
    );
    let _ = take_made_of_calls();
    let ds = decide_single(
        &standby_store,
        &standby_objects,
        frame_for(MODEL, 4, 4),
        now,
    );
    assert_eq!(
        take_made_of_calls(),
        0,
        "standby first decision zero made_of"
    );
    assert!(first_target(&ds).is_some());

    // Spec 4: named profile override keeps default front at cell head (0 made_of) and falls back
    // lazily for the named profile once without displacing the default head.
    door.apply(NAMED_OVERRIDE_YAML.as_bytes().to_vec(), Format::Yaml)
        .expect("gen 4 applies");
    let gen4 = model_gen(&objects, MODEL);
    let lent4 = objects.lent(&gen4, Role::Single);
    let default_head = store
        .snapshot()
        .front()
        .members_kept(lent4)
        .expect("default front pre-filled at ListCell head under override: allowed")
        as *const _;
    let _ = take_made_of_calls();
    let default_pick = decide_single(&store, &objects, frame_for(MODEL, 5, 5), now);
    assert_eq!(take_made_of_calls(), 0, "default request hits warm head");
    assert!(first_target(&default_pick).is_some());

    let named_frame = |id: u8| proto::DecideRequest {
        named_profile: b"turns".to_vec(),
        ..frame_for(MODEL, id, u64::from(id))
    };
    let _ = take_made_of_calls();
    let named1 = decide_single(&store, &objects, named_frame(6), now);
    assert!(
        take_made_of_calls() >= 1,
        "named override builds its own variant lazily on first use"
    );
    assert!(first_target(&named1).is_some());

    let _ = take_made_of_calls();
    let named2 = decide_single(&store, &objects, named_frame(7), now);
    assert_eq!(
        take_made_of_calls(),
        0,
        "second named override reuses entry"
    );
    assert!(first_target(&named2).is_some());
    let head_after = store
        .snapshot()
        .front()
        .members_kept(lent4)
        .expect("default front remains at ListCell head after named override")
        as *const _;
    assert_eq!(
        default_head, head_after,
        "default PoolMembers at ListCell head was neither rebuilt nor displaced"
    );
}

#[tokio::test]
async fn untagged_fleet_and_async_warmer_task_prefill_and_coalesce_bursts() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(preset("power_of_two", 1))
        .expect("spec applies");
    let mut warmer = ListWarmer::new(Arc::clone(&store), Arc::clone(&objects));

    // Burst of 16 tagged workers coalesces into a single made_of build for the final generation.
    for i in 0..16 {
        ready(
            &store,
            &objects,
            &format!("burst{i}"),
            MODEL,
            Role::Single,
            WireModes::GRPC,
        );
    }
    let _ = take_made_of_calls();
    assert!(warmer.drain());
    assert_eq!(
        take_made_of_calls(),
        1,
        "burst of 16 registrations on one model must coalesce to 1 made_of build"
    );

    // Untagged worker (UNKNOWN_MODEL_ID) pre-fills global_generation().
    write_models(&store, &objects, "http://untagged0:8000", 1, Vec::new());
    assert!(warmer.drain());
    let global = objects.registry().global_generation();
    assert!(
        store
            .snapshot()
            .front()
            .members_kept(objects.lent(&global, Role::Single))
            .is_some(),
        "untagged worker must pre-fill global generation ListCell"
    );
    let now = Instant::now();
    let _ = take_made_of_calls();
    let fleet_decision = decide_single(&store, &objects, frame_for(UNKNOWN_MODEL_ID, 1, 1), now);
    assert_eq!(
        take_made_of_calls(),
        0,
        "UNKNOWN_MODEL_ID decision must perform zero made_of builds"
    );
    assert!(first_target(&fleet_decision).is_some());

    // Rotate the standing generation cold and await startup warm_all() before registering live0,
    // so live0 can only be warmed by the event loop.
    objects.registry().publish_again();
    let startup_gen = model_gen(&objects, MODEL);
    assert!(
        store
            .snapshot()
            .front()
            .members_kept(objects.lent(&startup_gen, Role::Single))
            .is_none(),
        "rotated generation must start cold before ListWarmer::run startup"
    );

    let (stop_tx, stop_rx) = watch::channel(false);
    let mut tasks = JoinSet::new();
    tasks.spawn(warmer.run(stop_rx));

    settled(|| {
        store
            .snapshot()
            .front()
            .members_kept(objects.lent(&startup_gen, Role::Single))
            .is_some()
    })
    .await;

    ready(
        &store,
        &objects,
        "live0",
        OTHER_MODEL,
        Role::Single,
        WireModes::GRPC,
    );
    let live_gen = model_gen(&objects, OTHER_MODEL);
    assert!(
        store
            .snapshot()
            .front()
            .members_kept(objects.lent(&live_gen, Role::Single))
            .is_none(),
        "live0 must start cold after startup warm_all() has finished"
    );
    settled(|| {
        objects
            .registry()
            .model_generation(OTHER_MODEL)
            .is_some_and(|g| {
                g.lent_if_cut(Role::Single)
                    .is_some_and(|lent| store.snapshot().front().members_kept(lent).is_some())
            })
    })
    .await;

    let _ = take_made_of_calls();
    let live_decision = decide_single(&store, &objects, frame_for(OTHER_MODEL, 2, 2), now);
    assert_eq!(
        take_made_of_calls(),
        0,
        "async ListWarmer task must pre-fill cell before first decision"
    );
    assert!(first_target(&live_decision).is_some());

    stop_tx.send_replace(true);
    tasks
        .join_next()
        .await
        .expect("warmer task ran")
        .expect("warmer task exits cleanly on stop");
}

#[test]
fn stale_snapshot_does_not_stamp_retired_applied_into_reloaded_cell() {
    let store = Arc::new(MemoryStore::new());
    let objects = Arc::new(Objects::new(Arc::new(WorkerRegistry::new())));
    let lag = Lag::new(Duration::ZERO).1;
    let door = Generations::stating(
        Arc::clone(&store),
        stock(),
        Arc::clone(&objects),
        None,
        lag,
        None,
    );

    ready(&store, &objects, "w0", MODEL, Role::Single, WireModes::GRPC);
    door.apply(POWER_OF_TWO_YAML.as_bytes().to_vec(), Format::Yaml)
        .expect("gen 1 applies");
    let mut stale_world = store.snapshot();

    // Advance spec directly and rotate cells so the cell is fresh while stale_world is retired.
    store
        .apply(preset("least_load", 2))
        .expect("gen 2 applies directly");
    objects.registry().publish_again();
    let reloaded = model_gen(&objects, MODEL);
    let lent = objects.lent(&reloaded, Role::Single);
    assert!(
        store.snapshot().front().members_kept(lent).is_none(),
        "freshly rotated cell starts empty"
    );

    warm_generation(&store, &mut stale_world, &objects, &reloaded, false);
    assert_eq!(
        stale_world.spec().generation(),
        2,
        "warm_generation refreshes stale snapshot to current generation"
    );
    assert!(
        store.snapshot().front().members_kept(lent).is_some(),
        "warm_generation must refresh stale snapshot and install current applied at cell head"
    );
}

fn ring_frame(model: &str, id: u8, key: &str, position: u64) -> proto::DecideRequest {
    let mut frame = frame_for(model, id, u64::from(id));
    let facts = frame.facts.as_mut().expect("frame has facts");
    facts.session_key = Some(proto::Identity {
        form: Some(proto::identity::Form::Plain(key.to_owned())),
    });
    facts.ring_positions = vec![position];
    frame
}

fn toggle_status(
    registry: &WorkerRegistry<Members>,
    worker_id: &smg_worker::registry::WorkerId,
    count: usize,
) {
    for i in 0..count {
        let next = if i % 2 == 0 {
            ObjectStatus::NotReady
        } else {
            ObjectStatus::Ready
        };
        assert!(
            registry.transition_status(worker_id, next).is_some(),
            "status toggle {i} must emit StatusChanged"
        );
    }
}

struct FloodGuard {
    done: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<bool>>,
}

impl FloodGuard {
    fn finish(mut self) {
        self.done.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let timed_out = handle.join().expect("flood producer thread must not panic");
            assert!(
                !timed_out,
                "flood producer hit its independent deadline before warmer finished"
            );
        }
    }
}

impl Drop for FloodGuard {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let res = handle.join();
            if !thread::panicking() {
                let timed_out = res.expect("flood producer thread must not panic");
                assert!(
                    !timed_out,
                    "flood producer hit its independent deadline before warmer finished"
                );
            }
        }
    }
}

#[test]
fn ring_spec_reload_keeps_global_generation_lazy_on_tagged_only_fleet() {
    let (store, objects, door) = stating_controller();
    for i in 0..8 {
        ready(
            &store,
            &objects,
            &format!("ch{i}"),
            MODEL,
            Role::Single,
            WireModes::GRPC,
        );
    }

    let _ = take_made_of_calls();
    door.apply(CONSISTENT_HASHING_YAML.as_bytes().to_vec(), Format::Yaml)
        .expect("ring spec applies");
    assert_eq!(
        take_made_of_calls(),
        1,
        "tagged-only ring reload must warm only the model generation and not double-build the fleet cut"
    );

    let global = objects.registry().global_generation();
    let fleet_lent = global
        .lent_if_cut(Role::Single)
        .expect("warm_rings cuts the fleet generation under a ring spec");
    assert!(
        store.snapshot().front().members_kept(fleet_lent).is_none(),
        "tagged-only fleet must keep global generation ListCell lazy even after ring-spec reload"
    );

    let m = model_gen(&objects, MODEL);
    assert!(
        store
            .snapshot()
            .front()
            .members_kept(objects.lent(&m, Role::Single))
            .is_some(),
        "model generation ListCell must be warmed on ring-spec reload"
    );

    let now = Instant::now();
    let model_pos = objects.ring(&m, MODEL).position("ring-k1");
    let _ = take_made_of_calls();
    let model_decision = decide_single(
        &store,
        &objects,
        ring_frame(MODEL, 1, "ring-k1", model_pos),
        now,
    );
    assert_eq!(
        take_made_of_calls(),
        0,
        "first ring decision on tagged model must perform zero made_of builds"
    );
    assert!(first_target(&model_decision).is_some());

    let fleet_pos = objects.ring(&global, UNKNOWN_MODEL_ID).position("fleet-k1");
    let _ = take_made_of_calls();
    let lazy_fleet = decide_single(
        &store,
        &objects,
        ring_frame(UNKNOWN_MODEL_ID, 2, "fleet-k1", fleet_pos),
        now,
    );
    assert_eq!(
        take_made_of_calls(),
        1,
        "unwarmed fleet cell still falls back lazily on UNKNOWN_MODEL_ID"
    );
    assert!(first_target(&lazy_fleet).is_some());

    write_models(&store, &objects, "http://untagged-ch:8000", 1, Vec::new());
    door.apply(LEAST_LOAD_YAML.as_bytes().to_vec(), Format::Yaml)
        .expect("intermediate non-ring reload applies");
    let _ = take_made_of_calls();
    door.apply(CONSISTENT_HASHING_YAML.as_bytes().to_vec(), Format::Yaml)
        .expect("mixed-fleet ring reload applies");
    assert_eq!(
        take_made_of_calls(),
        2,
        "ring reload with an untagged worker warms both fleet and model cells"
    );
    let global_mixed = objects.registry().global_generation();
    let mixed_pos = objects
        .ring(&global_mixed, UNKNOWN_MODEL_ID)
        .position("fleet-k2");
    let _ = take_made_of_calls();
    let warm_fleet = decide_single(
        &store,
        &objects,
        ring_frame(UNKNOWN_MODEL_ID, 3, "fleet-k2", mixed_pos),
        now,
    );
    assert_eq!(
        take_made_of_calls(),
        0,
        "UNKNOWN_MODEL_ID decision after mixed-fleet ring reload performs zero made_of builds"
    );
    assert!(first_target(&warm_fleet).is_some());
}

#[test]
fn multi_model_tagged_fleet_prefills_already_cut_global_generation_on_reload() {
    let (store, objects, door) = stating_controller();
    ready(
        &store,
        &objects,
        "mm-a",
        MODEL,
        Role::Single,
        WireModes::GRPC,
    );
    ready(
        &store,
        &objects,
        "mm-b",
        OTHER_MODEL,
        Role::Single,
        WireModes::GRPC,
    );

    // Before any wildcard decision, an uncut multi-model tagged fleet keeps global_generation lazy.
    let _ = take_made_of_calls();
    door.apply(POWER_OF_TWO_YAML.as_bytes().to_vec(), Format::Yaml)
        .expect("gen 1 applies");
    assert_eq!(
        take_made_of_calls(),
        2,
        "uncut multi-model fleet warms only its two model generations on non-ring apply"
    );
    assert!(
        objects
            .registry()
            .global_generation()
            .lent_if_cut(Role::Single)
            .is_none(),
        "uncut multi-model fleet must stay lazy before global_generation is cut"
    );

    // First wildcard UNKNOWN_MODEL_ID decision cuts and lazily fills global_generation once.
    let now = Instant::now();
    let _ = take_made_of_calls();
    let first_wildcard = decide_single(&store, &objects, frame_for(UNKNOWN_MODEL_ID, 1, 1), now);
    assert_eq!(
        take_made_of_calls(),
        1,
        "first wildcard decision lazily builds the uncut multi-model fleet cell once"
    );
    assert!(first_target(&first_wildcard).is_some());

    // Policy reload preserves the fleet cut and must prefill it so the next wildcard decision
    // does zero made_of work on the deciding thread.
    let _ = take_made_of_calls();
    door.apply(LEAST_LOAD_YAML.as_bytes().to_vec(), Format::Yaml)
        .expect("gen 2 applies");
    let reload_builds = take_made_of_calls();
    let global_reloaded = objects.registry().global_generation();
    let fleet_lent = global_reloaded
        .lent_if_cut(Role::Single)
        .expect("policy reload preserves the multi-model fleet cut");
    let fleet_warmed = store.snapshot().front().members_kept(fleet_lent).is_some();

    let _ = take_made_of_calls();
    let after_reload = decide_single(&store, &objects, frame_for(UNKNOWN_MODEL_ID, 2, 2), now);
    assert_eq!(
        take_made_of_calls(),
        0,
        "wildcard UNKNOWN_MODEL_ID decision after multi-model policy reload must perform zero made_of builds"
    );
    assert!(first_target(&after_reload).is_some());
    assert!(
        fleet_warmed,
        "multi-model reload must prefill the already-cut global_generation ListCell"
    );
    assert_eq!(
        reload_builds, 3,
        "multi-model reload over an already-cut fleet warms both models and the fleet cell"
    );

    // A ring-spec reload cuts global_generation during warm_rings and prefills it on a multi-model
    // tagged fleet before the first wildcard decision.
    let (r_store, r_objects, r_door) = stating_controller();
    ready(
        &r_store,
        &r_objects,
        "rmm-a",
        MODEL,
        Role::Single,
        WireModes::GRPC,
    );
    ready(
        &r_store,
        &r_objects,
        "rmm-b",
        OTHER_MODEL,
        Role::Single,
        WireModes::GRPC,
    );
    let _ = take_made_of_calls();
    r_door
        .apply(CONSISTENT_HASHING_YAML.as_bytes().to_vec(), Format::Yaml)
        .expect("ring spec applies");
    let ring_reload_builds = take_made_of_calls();
    let r_global = r_objects.registry().global_generation();
    let r_pos = r_objects
        .ring(&r_global, UNKNOWN_MODEL_ID)
        .position("mm-fleet-k1");
    let _ = take_made_of_calls();
    let ring_wildcard = decide_single(
        &r_store,
        &r_objects,
        ring_frame(UNKNOWN_MODEL_ID, 3, "mm-fleet-k1", r_pos),
        now,
    );
    assert_eq!(
        take_made_of_calls(),
        0,
        "first wildcard decision after multi-model ring reload must perform zero made_of builds"
    );
    assert!(first_target(&ring_wildcard).is_some());
    assert_eq!(
        ring_reload_builds, 3,
        "multi-model ring reload warms both models and the fleet cell cut by warm_rings"
    );

    // An uncut single-model tagged fleet stays lazy across policy reloads.
    let (s_store, s_objects, s_door) = stating_controller();
    ready(
        &s_store,
        &s_objects,
        "sm-a",
        MODEL,
        Role::Single,
        WireModes::GRPC,
    );
    ready(
        &s_store,
        &s_objects,
        "sm-b",
        MODEL,
        Role::Single,
        WireModes::GRPC,
    );
    let _ = take_made_of_calls();
    s_door
        .apply(POWER_OF_TWO_YAML.as_bytes().to_vec(), Format::Yaml)
        .expect("single-model spec applies");
    assert_eq!(take_made_of_calls(), 1);
    assert!(
        s_objects
            .registry()
            .global_generation()
            .lent_if_cut(Role::Single)
            .is_none(),
        "uncut single-model tagged fleet must stay lazy on initial apply"
    );
    let _ = take_made_of_calls();
    s_door
        .apply(LEAST_LOAD_YAML.as_bytes().to_vec(), Format::Yaml)
        .expect("single-model reload applies");
    assert_eq!(take_made_of_calls(), 1);
    assert!(
        s_objects
            .registry()
            .global_generation()
            .lent_if_cut(Role::Single)
            .is_none(),
        "uncut single-model tagged fleet must stay lazy across policy reload"
    );
}

#[test]
fn removal_and_replacement_after_model_refresh_warm_previously_indexed_model() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(preset("power_of_two", 1))
        .expect("spec applies");
    let mut warmer = ListWarmer::new(Arc::clone(&store), Arc::clone(&objects));

    write_models(
        &store,
        &objects,
        "http://r0:8000",
        1,
        vec![MODEL.to_owned()],
    );
    let r1_id = write_models(
        &store,
        &objects,
        "http://r1:8000",
        1,
        vec![MODEL.to_owned()],
    );
    assert!(warmer.drain());

    let registry = objects.registry();
    let r0_obj = registry
        .get_id_by_url("http://r0:8000")
        .expect("r0 registered");
    let r0_worker = registry.get(&r0_obj).expect("r0 worker");
    assert!(registry.refresh_models(&r0_worker, vec![ModelCard::new(OTHER_MODEL)]));

    let r0_row = objects.read_row_under("http://r0:8000").expect("r0 stands");
    objects
        .remove(&store, r0_row.id, r0_row.revision)
        .expect("remove r0");
    assert!(warmer.drain());

    let now = Instant::now();
    let _ = take_made_of_calls();
    let after_remove = decide_single(&store, &objects, frame_for(MODEL, 1, 1), now);
    assert_eq!(
        take_made_of_calls(),
        0,
        "first decision on {MODEL} after removing a refreshed worker must perform zero builds"
    );
    assert_eq!(first_target(&after_remove), Some(r1_id));

    write_models(
        &store,
        &objects,
        "http://r2:8000",
        1,
        vec![MODEL.to_owned()],
    );
    assert!(warmer.drain());

    let r2_obj = registry
        .get_id_by_url("http://r2:8000")
        .expect("r2 registered");
    let r2_worker = registry.get(&r2_obj).expect("r2 worker");
    assert!(registry.refresh_models(&r2_worker, vec![ModelCard::new(OTHER_MODEL)]));

    write_models(
        &store,
        &objects,
        "http://r2:8000",
        2,
        vec![OTHER_MODEL.to_owned()],
    );
    assert!(warmer.drain());

    let _ = take_made_of_calls();
    let after_replace = decide_single(&store, &objects, frame_for(MODEL, 2, 2), now);
    assert_eq!(
        take_made_of_calls(),
        0,
        "first decision on {MODEL} after replacing a refreshed worker must perform zero builds"
    );
    assert_eq!(first_target(&after_replace), Some(r1_id));

    let _ = take_made_of_calls();
    let other_decision = decide_single(&store, &objects, frame_for(OTHER_MODEL, 3, 3), now);
    assert_eq!(
        take_made_of_calls(),
        0,
        "replacement model {OTHER_MODEL} must also be warmed"
    );
    assert!(first_target(&other_decision).is_some());
}

#[test]
fn drain_bounds_event_budget_and_stops_collecting_on_lag() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(preset("power_of_two", 1))
        .expect("spec applies");
    ready(&store, &objects, "b0", MODEL, Role::Single, WireModes::GRPC);
    let mut warmer = ListWarmer::new(Arc::clone(&store), Arc::clone(&objects));

    let registry = objects.registry();
    let b0_obj = registry
        .get_id_by_url("http://b0:8000")
        .expect("b0 registered");
    toggle_status(registry, &b0_obj, MAX_BATCH_EVENTS);
    ready(
        &store,
        &objects,
        "after-budget",
        OTHER_MODEL,
        Role::Single,
        WireModes::GRPC,
    );

    assert!(warmer.drain());
    let other_gen = model_gen(&objects, OTHER_MODEL);
    assert!(
        store
            .snapshot()
            .front()
            .members_kept(objects.lent(&other_gen, Role::Single))
            .is_none(),
        "one drain call must stop at the fixed event budget before reaching event 65"
    );

    assert!(warmer.drain());
    let now = Instant::now();
    let _ = take_made_of_calls();
    let decision = decide_single(&store, &objects, frame_for(OTHER_MODEL, 1, 1), now);
    assert_eq!(
        take_made_of_calls(),
        0,
        "second drain call must process the remaining event and warm {OTHER_MODEL}"
    );
    assert!(first_target(&decision).is_some());

    // Overflow the 1024-event broadcast ring and verify drain stops collecting on lag.
    let mut lag_warmer = ListWarmer::new(Arc::clone(&store), Arc::clone(&objects));
    toggle_status(registry, &b0_obj, 1_050);
    for i in 0..80 {
        write_models(
            &store,
            &objects,
            &format!("http://lag{i}:8000"),
            1,
            vec!["lag-model".to_owned()],
        );
    }

    assert!(lag_warmer.drain());
    assert_eq!(
        lag_warmer.models.capacity(),
        0,
        "lag must stop collecting immediately instead of draining post-lag events into scratch vec"
    );
    let _ = take_made_of_calls();
    let lag_decision = decide_single(&store, &objects, frame_for("lag-model", 2, 2), now);
    assert_eq!(
        take_made_of_calls(),
        0,
        "lag recovery must reconcile lag-model directly from the registry"
    );
    assert!(first_target(&lag_decision).is_some());

    ready(
        &store,
        &objects,
        "post-lag",
        "post-lag-model",
        Role::Single,
        WireModes::GRPC,
    );
    assert!(lag_warmer.drain());
    let _ = take_made_of_calls();
    let post_lag = decide_single(&store, &objects, frame_for("post-lag-model", 3, 3), now);
    assert_eq!(
        take_made_of_calls(),
        0,
        "events arriving after lag recovery must still be warmed"
    );
    assert!(first_target(&post_lag).is_some());
}

#[tokio::test]
async fn sustained_registry_traffic_never_starves_warming_or_shutdown() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(preset("power_of_two", 1))
        .expect("spec applies");
    ready(&store, &objects, "t0", MODEL, Role::Single, WireModes::GRPC);
    let registry = Arc::clone(objects.registry());
    let t0_obj = registry
        .get_id_by_url("http://t0:8000")
        .expect("t0 registered");

    // Deterministic pinned poll: startup, one bounded batch with an observable registration,
    // yield, then stop before batch 2.
    let warmer = ListWarmer::new(Arc::clone(&store), Arc::clone(&objects));
    registry.publish_again();
    let cold_gen = model_gen(&objects, MODEL);
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut run = pin!(warmer.run(stop_rx));
    let mut cx = Context::from_waker(Waker::noop());

    assert!(
        run.as_mut().poll(&mut cx).is_pending(),
        "startup poll must warm standing cells and park on select"
    );
    assert!(
        store
            .snapshot()
            .front()
            .members_kept(objects.lent(&cold_gen, Role::Single))
            .is_some(),
        "startup poll must warm rotated standing generation"
    );

    toggle_status(&registry, &t0_obj, MAX_BATCH_EVENTS - 2);
    ready(
        &store,
        &objects,
        "in-batch",
        "in-batch-model",
        Role::Single,
        WireModes::GRPC,
    );
    ready(
        &store,
        &objects,
        "after-stop",
        "after-stop-model",
        Role::Single,
        WireModes::GRPC,
    );
    let in_batch_gen = model_gen(&objects, "in-batch-model");
    let after_stop_gen = model_gen(&objects, "after-stop-model");
    assert!(
        store
            .snapshot()
            .front()
            .members_kept(objects.lent(&in_batch_gen, Role::Single))
            .is_none(),
        "in-batch-model must start cold before batch 1 runs"
    );

    assert!(
        run.as_mut().poll(&mut cx).is_pending(),
        "batch 1 poll must process one bounded batch and yield"
    );
    assert!(
        store
            .snapshot()
            .front()
            .members_kept(objects.lent(&in_batch_gen, Role::Single))
            .is_some(),
        "batch 1 must have processed and warmed in-batch-model"
    );
    assert!(
        store
            .snapshot()
            .front()
            .members_kept(objects.lent(&after_stop_gen, Role::Single))
            .is_none(),
        "run() must yield after one bounded batch instead of draining past the event budget"
    );

    stop_tx.send_replace(true);
    assert!(
        run.as_mut().poll(&mut cx).is_ready(),
        "run() must observe stop immediately after yield and exit"
    );
    assert!(
        store
            .snapshot()
            .front()
            .members_kept(objects.lent(&after_stop_gen, Role::Single))
            .is_none(),
        "run() must recheck stop after yielding before starting the next batch"
    );

    // Live concurrent flood thread inducing lag while warming a new model and shutting down.
    let warmer2 = ListWarmer::new(Arc::clone(&store), Arc::clone(&objects));
    registry.publish_again();
    let cold_gen2 = model_gen(&objects, MODEL);
    let (stop_tx2, stop_rx2) = watch::channel(false);
    let mut tasks2 = JoinSet::new();
    tasks2.spawn(warmer2.run(stop_rx2));
    settled(|| {
        store
            .snapshot()
            .front()
            .members_kept(objects.lent(&cold_gen2, Role::Single))
            .is_some()
    })
    .await;

    let done = Arc::new(AtomicBool::new(false));
    let sent = Arc::new(AtomicUsize::new(0));
    let flood_done = Arc::clone(&done);
    let flood_sent = Arc::clone(&sent);
    let flood_reg = Arc::clone(&registry);
    let flood_id = t0_obj.clone();
    let flood_deadline = Instant::now() + Duration::from_secs(10);
    let flood_guard = FloodGuard {
        done: Arc::clone(&done),
        handle: Some(thread::spawn(move || {
            let mut flip = false;
            while !flood_done.load(Ordering::Relaxed) {
                if Instant::now() >= flood_deadline {
                    return true;
                }
                let next = if flip {
                    ObjectStatus::Ready
                } else {
                    ObjectStatus::NotReady
                };
                flip = !flip;
                if flood_reg.transition_status(&flood_id, next).is_some() {
                    flood_sent.fetch_add(1, Ordering::Relaxed);
                }
            }
            false
        })),
    };

    timeout(
        Duration::from_secs(5),
        settled(|| sent.load(Ordering::Relaxed) >= 2_048),
    )
    .await
    .expect("flood thread produced > 2048 events");

    ready(
        &store,
        &objects,
        "during-flood",
        OTHER_MODEL,
        Role::Single,
        WireModes::GRPC,
    );
    timeout(
        Duration::from_secs(5),
        settled(|| {
            registry.model_generation(OTHER_MODEL).is_some_and(|g| {
                g.lent_if_cut(Role::Single)
                    .is_some_and(|lent| store.snapshot().front().members_kept(lent).is_some())
            })
        }),
    )
    .await
    .expect("warmer must warm new model generation under sustained registry traffic");

    stop_tx2.send_replace(true);
    timeout(Duration::from_secs(5), tasks2.join_next())
        .await
        .expect("warmer must observe shutdown under sustained registry traffic")
        .expect("warmer2 task ran")
        .expect("warmer2 task exits cleanly on stop");
    flood_guard.finish();

    let now = Instant::now();
    let _ = take_made_of_calls();
    let decision = decide_single(&store, &objects, frame_for(OTHER_MODEL, 4, 4), now);
    assert_eq!(
        take_made_of_calls(),
        0,
        "model warmed during sustained flood must perform zero builds on first decision"
    );
    assert!(first_target(&decision).is_some());
}

#[test]
fn lagged_broadcast_eviction_recovers_via_warm_all_in_drain_and_run() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(preset("power_of_two", 1))
        .expect("spec applies");
    ready(
        &store,
        &objects,
        "lag-base",
        MODEL,
        Role::Single,
        WireModes::GRPC,
    );
    let registry = objects.registry();
    let base_id = registry
        .get_id_by_url("http://lag-base:8000")
        .expect("lag-base registered");
    let now = Instant::now();

    // Register first and flood 1100 StatusChanged after so the Registered event falls out of the
    // 1024-event broadcast ring; only the warm_all fallback on TryRecvError::Lagged can warm it.
    let mut drain_warmer = ListWarmer::new(Arc::clone(&store), Arc::clone(&objects));
    ready(
        &store,
        &objects,
        "evicted-drain",
        "evicted-drain-model",
        Role::Single,
        WireModes::GRPC,
    );
    let drain_gen = model_gen(&objects, "evicted-drain-model");
    assert!(
        store
            .snapshot()
            .front()
            .members_kept(objects.lent(&drain_gen, Role::Single))
            .is_none(),
        "evicted-drain-model must start cold before lag recovery"
    );
    toggle_status(registry, &base_id, 1_100);

    assert!(
        drain_warmer.drain(),
        "TryRecvError::Lagged must recover and keep the warmer open"
    );
    assert!(
        store
            .snapshot()
            .front()
            .members_kept(objects.lent(&drain_gen, Role::Single))
            .is_some(),
        "warm_all fallback must fill the model whose Registered event was evicted"
    );
    let _ = take_made_of_calls();
    let drain_decision = decide_single(
        &store,
        &objects,
        frame_for("evicted-drain-model", 1, 1),
        now,
    );
    assert_eq!(
        take_made_of_calls(),
        0,
        "first decision after TryRecvError::Lagged recovery must perform zero builds"
    );
    assert!(first_target(&drain_decision).is_some());

    // Drive RecvError::Lagged inside run() with the same register-first eviction order.
    let run_warmer = ListWarmer::new(Arc::clone(&store), Arc::clone(&objects));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut run = pin!(run_warmer.run(stop_rx));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(
        run.as_mut().poll(&mut cx).is_pending(),
        "startup poll must warm standing cells and park on select"
    );

    ready(
        &store,
        &objects,
        "evicted-run",
        "evicted-run-model",
        Role::Single,
        WireModes::GRPC,
    );
    let run_gen = model_gen(&objects, "evicted-run-model");
    assert!(
        store
            .snapshot()
            .front()
            .members_kept(objects.lent(&run_gen, Role::Single))
            .is_none(),
        "evicted-run-model must start cold before RecvError::Lagged"
    );
    toggle_status(registry, &base_id, 1_100);

    assert!(
        run.as_mut().poll(&mut cx).is_pending(),
        "RecvError::Lagged must not exit run() like Closed"
    );
    assert!(
        store
            .snapshot()
            .front()
            .members_kept(objects.lent(&run_gen, Role::Single))
            .is_some(),
        "RecvError::Lagged must recover via warm_all and fill evicted-run-model"
    );
    let _ = take_made_of_calls();
    let run_decision = decide_single(&store, &objects, frame_for("evicted-run-model", 2, 2), now);
    assert_eq!(
        take_made_of_calls(),
        0,
        "first decision after RecvError::Lagged recovery must perform zero builds"
    );
    assert!(first_target(&run_decision).is_some());

    assert!(
        run.as_mut().poll(&mut cx).is_pending(),
        "run() must resume select after yield_now"
    );
    ready(
        &store,
        &objects,
        "post-run-lag",
        "post-run-lag-model",
        Role::Single,
        WireModes::GRPC,
    );
    assert!(
        run.as_mut().poll(&mut cx).is_pending(),
        "run() must process new events on its resubscribed receiver"
    );
    let post_gen = model_gen(&objects, "post-run-lag-model");
    assert!(
        store
            .snapshot()
            .front()
            .members_kept(objects.lent(&post_gen, Role::Single))
            .is_some(),
        "events arriving after RecvError::Lagged recovery must still be warmed"
    );

    stop_tx.send_replace(true);
    assert!(
        run.as_mut().poll(&mut cx).is_ready(),
        "run() must exit cleanly once stop is set"
    );
}

#[test]
fn snapshot_restore_of_ring_policy_warms_rings_and_prefills_global_list_before_first_wildcard_decision(
) {
    use crate::{
        service::{controller::replication::standby::Follower, replication::Log},
        store::{Journal, Position, StoreCheckpoint},
    };

    let (leader_store, leader_objects, leader_door) = stating_controller();
    ready(
        &leader_store,
        &leader_objects,
        "rmm-a",
        MODEL,
        Role::Single,
        WireModes::GRPC,
    );
    ready(
        &leader_store,
        &leader_objects,
        "rmm-b",
        OTHER_MODEL,
        Role::Single,
        WireModes::GRPC,
    );
    leader_door
        .apply(CONSISTENT_HASHING_YAML.as_bytes().to_vec(), Format::Yaml)
        .expect("leader ring spec applies");
    let told = leader_door.standing_sent();
    let mut cut = leader_objects.checkpoint(&leader_store);
    cut.at = Position { seq: 3, term: 1 };
    let cut = StoreCheckpoint {
        at: cut.at,
        epoch: cut.epoch.max(1),
        rows: cut.rows,
    };

    let log = Arc::new(Log::new(64));
    let journal: Arc<dyn Journal> = Arc::<Log>::clone(&log);
    let standby_store = Arc::new(MemoryStore::journaled(journal));
    let standby_objects = Arc::new(
        Objects::new(Arc::new(WorkerRegistry::new())).with_overload_thresholds(OVERLOAD_START),
    );
    let catalog = Arc::new(Controller::served_catalog(StageRegistry::builtin()));
    let lag = Lag::new(Duration::ZERO).1;
    let standby_door = Arc::new(Generations::stating(
        Arc::clone(&standby_store),
        catalog,
        Arc::clone(&standby_objects),
        None,
        lag,
        None,
    ));
    let follower = Follower::new(
        Arc::clone(&standby_store),
        log,
        Arc::clone(&standby_objects),
    )
    .through(standby_door);

    assert_eq!(
        follower.restore(cut, Some(&told), Default::default()),
        Ok(true)
    );
    assert!(
        model_gen(&standby_objects, MODEL).ring_weak().is_some(),
        "model A ring must be pre-warmed on snapshot restore"
    );
    assert!(
        model_gen(&standby_objects, OTHER_MODEL)
            .ring_weak()
            .is_some(),
        "model B ring must be pre-warmed on snapshot restore"
    );
    let global = standby_objects.registry().global_generation();
    assert!(
        global.ring_weak().is_some(),
        "fleet ring must be pre-warmed on snapshot restore"
    );

    let now = Instant::now();
    let pos = standby_objects
        .ring(&global, UNKNOWN_MODEL_ID)
        .position("mm-fleet-k1");
    let _ = take_made_of_calls();
    let decided = decide_single(
        &standby_store,
        &standby_objects,
        ring_frame(UNKNOWN_MODEL_ID, 3, "mm-fleet-k1", pos),
        now,
    );
    assert_eq!(
        take_made_of_calls(),
        0,
        "first wildcard decision after ring snapshot restore must perform zero made_of builds"
    );
    assert!(first_target(&decided).is_some());
}

fn take_on_path_conversions() -> (usize, usize) {
    use crate::engine::records::ON_PATH_WORK;

    ON_PATH_WORK.replace((0, 0))
}

#[tokio::test(start_paused = true)]
async fn concurrent_controller_deciders_on_fresh_load_snapshot_pay_zero_on_path_conversions() {
    use std::sync::Barrier;

    use smg_worker::load::state::one_rank_load;

    use crate::service::controller::frame_loads::{tell_engine, LoadFeed};

    let store = Arc::new(MemoryStore::new());
    store
        .apply(preset("least_load", 1))
        .expect("apply least-load spec");
    let objects = Arc::new(Objects::new(Arc::new(WorkerRegistry::new())));
    let mut urls = Vec::new();
    for i in 0..16usize {
        let name = format!("ll-red-{i}");
        let id = ready(
            &store,
            &objects,
            &name,
            MODEL,
            Role::Single,
            WireModes::HTTP,
        );
        urls.push((format!("http://{name}:8000"), id));
    }
    super::warm_all(&store, &objects);

    let (raw_tx, raw_rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let (decider_tx, mut decider_rx) = watch::channel(Arc::clone(&raw_rx.borrow()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut teller = JoinSet::new();
    teller.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        LoadFeed(raw_rx, Some(decider_tx)),
        stop_rx,
    ));
    tokio::task::yield_now().await;

    let snap = LoadSnapshot::from_loads_for_test(
        urls.iter()
            .enumerate()
            .map(|(i, (u, _))| {
                let queued = if i == 9 { 0 } else { 5_000 + i as i32 * 100 };
                (u.clone(), one_rank_load(queued, 0.1, 1_000.0))
            })
            .collect(),
    );
    raw_tx.send_replace(Arc::clone(&snap));
    timeout(Duration::from_secs(5), decider_rx.changed())
        .await
        .expect("decider channel receives pre-converted snapshot")
        .expect("decider channel open");
    let published = Arc::clone(&decider_rx.borrow_and_update());
    assert!(Arc::ptr_eq(&published, &snap));

    let now = Instant::now();
    let barrier = Arc::new(Barrier::new(4));
    let on_path = Arc::new(AtomicUsize::new(0));
    let fallbacks = Arc::new(AtomicUsize::new(0));
    let expected = urls[9].1;
    thread::scope(|scope| {
        for caller in 0..4u8 {
            let (store, objects, snap, barrier, on_path, fallbacks) = (
                Arc::clone(&store),
                Arc::clone(&objects),
                Arc::clone(&published),
                Arc::clone(&barrier),
                Arc::clone(&on_path),
                Arc::clone(&fallbacks),
            );
            scope.spawn(move || {
                let _ = take_on_path_conversions();
                let mut buffers = FrameBuffers::default();
                let own = Part::default();
                barrier.wait();
                for turn in 0..8u8 {
                    let frame = frame_for(MODEL, caller * 16 + turn, u64::from(turn));
                    let request = Checked::new(frame).expect("valid frame");
                    let taken = taken_at(&request, GATEWAY, (now, now), None);
                    let decision = store
                        .deciding(|w| {
                            decide(&store, w, &objects, &taken, &mut buffers, &snap, &own)
                        })
                        .expect("engine decides")
                        .0;
                    assert_eq!(first_target(&decision), Some(expected));
                }
                let (c, f) = take_on_path_conversions();
                on_path.fetch_add(c, Ordering::Relaxed);
                fallbacks.fetch_add(f, Ordering::Relaxed);
            });
        }
    });
    let _ = stop_tx.send(true);
    let _ = teller.join_next().await;
    assert_eq!(
        (
            on_path.load(Ordering::Relaxed),
            fallbacks.load(Ordering::Relaxed)
        ),
        (0, 0),
        "concurrent controller deciders on a fresh LoadSnapshot must pay zero on-path conversions"
    );
}

#[tokio::test(start_paused = true)]
async fn pd_epd_and_copies_preconvert_load_rows_off_path() {
    use smg_worker::load::state::one_rank_load;

    use crate::{
        document::spec::CopySpec,
        service::controller::frame_loads::{tell_engine, LoadFeed},
    };

    let epd_json = r#"{
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" },
            "ll": { "filter": ["healthy"], "score": ["least-load"], "pick": "best" }
        },
        "bindings": [
            { "plan": "epd", "profile": { "prefill": "rr", "decode": "ll", "encode": "ll" } }
        ]
    }"#;
    let document: PolicySpec = serde_json::from_str(epd_json).expect("valid epd spec");
    let digest = document.digest().expect("digest");
    let epd_spec =
        AppliedSpec::validate_digested(&document, digest, &StageRegistry::builtin(), &[])
            .expect("validate epd");

    let store = Arc::new(MemoryStore::new());
    store.apply(epd_spec).expect("apply epd");
    let objects = Arc::new(Objects::new(Arc::new(WorkerRegistry::new())));
    let p0 = ready(
        &store,
        &objects,
        "epd-p0",
        MODEL,
        Role::Prefill,
        WireModes::HTTP,
    );
    let d0 = ready(
        &store,
        &objects,
        "epd-d0",
        MODEL,
        Role::Decode,
        WireModes::HTTP,
    );
    let d1 = ready(
        &store,
        &objects,
        "epd-d1",
        MODEL,
        Role::Decode,
        WireModes::HTTP,
    );
    let _e0 = ready(
        &store,
        &objects,
        "epd-e0",
        MODEL,
        Role::Encode,
        WireModes::HTTP,
    );
    let _e1 = ready(
        &store,
        &objects,
        "epd-e1",
        MODEL,
        Role::Encode,
        WireModes::HTTP,
    );
    let _ = (p0, d0);
    super::warm_all(&store, &objects);

    let (raw_tx, raw_rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let (dec_tx, mut dec_rx) = watch::channel(Arc::clone(&raw_rx.borrow()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut teller = JoinSet::new();
    teller.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        LoadFeed(raw_rx, Some(dec_tx)),
        stop_rx,
    ));
    tokio::task::yield_now().await;

    let snap = LoadSnapshot::from_loads_for_test(vec![
        ("http://epd-p0:8000".into(), one_rank_load(10, 0.1, 1_000.0)),
        (
            "http://epd-d0:8000".into(),
            one_rank_load(9_000, 0.1, 1_000.0),
        ),
        ("http://epd-d1:8000".into(), one_rank_load(0, 0.1, 1_000.0)),
        (
            "http://epd-e0:8000".into(),
            one_rank_load(9_000, 0.1, 1_000.0),
        ),
        ("http://epd-e1:8000".into(), one_rank_load(0, 0.1, 1_000.0)),
    ]);
    raw_tx.send_replace(Arc::clone(&snap));
    timeout(Duration::from_secs(5), dec_rx.changed())
        .await
        .expect("decider rx updates")
        .expect("open");
    let published = Arc::clone(&dec_rx.borrow_and_update());

    let gen = model_gen(&objects, MODEL);
    let counts = store.deciding(|w| {
        [Role::Prefill, Role::Decode, Role::Encode].map(|role| {
            let lent = objects.lent(&gen, role);
            w.front().members_of(lent).conversions()
        })
    });
    assert_eq!(
        counts,
        [1, 1, 1],
        "pair and encode roles must all pre-convert so pair prepare_kept pays zero on-path work"
    );

    let now = Instant::now();
    let _ = take_on_path_conversions();
    let req = Checked::new(pair_frame(MODEL, 1)).expect("valid pair frame");
    let taken = taken_at(&req, GATEWAY, (now, now), None);
    let mut buffers = FrameBuffers::default();
    let own = Part::default();
    let (decision, _) = store
        .deciding(|w| decide_pair(&store, w, &objects, &taken, &mut buffers, &published, &own))
        .expect("decide pair");
    let decode_picked = decision
        .pick()
        .and_then(|p| p.targets.first())
        .and_then(|t| t.pair.map(|pair| pair.decode_id));
    assert_eq!(decode_picked, Some(d1));
    assert_eq!(take_on_path_conversions(), (0, 0));

    let _ = stop_tx.send(true);
    let _ = teller.join_next().await;

    // Mirror copies_world also pre-converts off-path.
    let mut copy_doc = PolicySpec::preset("least_load").expect("preset");
    copy_doc.generation = 1;
    copy_doc.view.labels = vec!["lane=live".into(), "lane=trial".into()];
    copy_doc.bindings[0].labels = vec!["lane=live".into()];
    copy_doc.bindings[0].shadow = Some(CopySpec {
        labels: vec!["lane=trial".into()],
        percent: Some(100),
        live_workers: None,
    });
    let catalog = StageRegistry::builtin()
        .holding_labels()
        .sending_copies()
        .stating_places_by_frames();
    let copy_spec = AppliedSpec::validate_in(&copy_doc, &catalog, &[]).expect("copy spec");
    let copy_store = Arc::new(MemoryStore::new());
    copy_store.apply(copy_spec).expect("apply copy spec");
    let copy_objects = Arc::new(Objects::new(Arc::new(WorkerRegistry::new())));
    let mut f0 = WorkerFacts {
        key: "http://cp-0:8000".into(),
        engine: "http://cp-0:8000".into(),
        incarnation: 1,
        role: Role::Single,
        wire_modes: WireModes::HTTP,
        models: vec![MODEL.into()],
        dp_size: 1,
        max_running: Some(4),
        ..WorkerFacts::default()
    };
    f0.labels.insert("lane".into(), "trial".into());
    let mut f1 = WorkerFacts {
        key: "http://cp-1:8000".into(),
        engine: "http://cp-1:8000".into(),
        ..f0.clone()
    };
    f1.labels.insert("lane".into(), "trial".into());
    let _c0 = written_ready(&copy_store, &copy_objects, f0);
    let c1 = written_ready(&copy_store, &copy_objects, f1);
    super::warm_all(&copy_store, &copy_objects);

    let copy_snap = LoadSnapshot::from_loads_for_test(vec![
        (
            "http://cp-0:8000".into(),
            one_rank_load(9_000, 0.1, 1_000.0),
        ),
        ("http://cp-1:8000".into(), one_rank_load(0, 0.1, 1_000.0)),
    ]);
    copy_store.deciding(|w| {
        w.applied().preconvert_loads(&copy_snap, now, None, |_| {});
    });
    let _ = take_on_path_conversions();
    let req = Checked::new(frame_for(MODEL, 2, 2)).expect("valid frame");
    let taken = taken_at(&req, GATEWAY, (now, now), None);
    let mut buffers = FrameBuffers::default();
    let own = Part::default();
    let decision = copy_store
        .deciding(|w| {
            let cw = w.copies_world().expect("copies world");
            decide(
                &copy_store,
                cw,
                &copy_objects,
                &taken,
                &mut buffers,
                &copy_snap,
                &own,
            )
        })
        .expect("copies decide")
        .0;
    assert_eq!(first_target(&decision), Some(c1));
    assert_eq!(take_on_path_conversions(), (0, 0));
}

#[tokio::test(start_paused = true)]
async fn preconvert_all_never_force_cuts_uncut_fleet_and_preconverts_cut_fleet() {
    use smg_worker::load::state::one_rank_load;

    use crate::service::controller::frame_loads::{tell_engine, LoadFeed};

    let store = Arc::new(MemoryStore::new());
    store.apply(preset("least_load", 1)).expect("apply");
    let objects = Arc::new(Objects::new(Arc::new(WorkerRegistry::new())));
    let _w0 = ready(
        &store,
        &objects,
        "flt-0",
        MODEL,
        Role::Single,
        WireModes::HTTP,
    );
    super::warm_all(&store, &objects);
    assert!(!objects.registry().global_generation().is_cut());
    let _ = Members::take_cut_parts_calls();

    let (raw_tx, raw_rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let (dec_tx, mut dec_rx) = watch::channel(Arc::clone(&raw_rx.borrow()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut teller = JoinSet::new();
    teller.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        LoadFeed(raw_rx, Some(dec_tx)),
        stop_rx,
    ));
    tokio::task::yield_now().await;

    let snap1 = LoadSnapshot::from_loads_for_test(vec![(
        "http://flt-0:8000".into(),
        one_rank_load(100, 0.1, 1_000.0),
    )]);
    raw_tx.send_replace(Arc::clone(&snap1));
    timeout(Duration::from_secs(5), dec_rx.changed())
        .await
        .expect("snap1 published")
        .expect("open");
    assert!(
        !objects.registry().global_generation().is_cut(),
        "preconvert must never force-cut an uncut lazy fleet"
    );
    assert_eq!(Members::take_cut_parts_calls(), 0);

    // Registering a wildcard worker cuts and warms the fleet generation; the next snapshot
    // pre-converts it off-path.
    let w1 = ready(
        &store,
        &objects,
        "flt-1",
        UNKNOWN_MODEL_ID,
        Role::Single,
        WireModes::HTTP,
    );
    super::warm_all(&store, &objects);
    assert!(objects.registry().global_generation().is_cut());

    let snap2 = LoadSnapshot::from_loads_for_test(vec![
        (
            "http://flt-0:8000".into(),
            one_rank_load(9_000, 0.1, 1_000.0),
        ),
        ("http://flt-1:8000".into(), one_rank_load(0, 0.1, 1_000.0)),
    ]);
    raw_tx.send_replace(Arc::clone(&snap2));
    timeout(
        Duration::from_secs(5),
        dec_rx.wait_for(|s| Arc::ptr_eq(s, &snap2)),
    )
    .await
    .expect("snap2 published")
    .expect("open");
    let published = Arc::clone(&dec_rx.borrow_and_update());

    let now = Instant::now();
    let _ = take_on_path_conversions();
    let req = Checked::new(frame_for(UNKNOWN_MODEL_ID, 3, 3)).expect("valid wildcard frame");
    let taken = taken_at(&req, GATEWAY, (now, now), None);
    let mut buffers = FrameBuffers::default();
    let own = Part::default();
    let decision = store
        .deciding(|w| decide(&store, w, &objects, &taken, &mut buffers, &published, &own))
        .expect("wildcard decides")
        .0;
    assert_eq!(first_target(&decision), Some(w1));
    assert_eq!(take_on_path_conversions(), (0, 0));

    let _ = stop_tx.send(true);
    let _ = teller.join_next().await;
}

#[tokio::test(start_paused = true)]
async fn spec_reload_and_membership_events_preconvert_new_generations_off_path() {
    use smg_worker::load::state::one_rank_load;

    use crate::service::controller::frame_loads::{tell_engine, LoadFeed};

    let (store, objects, door) = stating_controller();
    let _w0 = ready(
        &store,
        &objects,
        "rel-0",
        MODEL,
        Role::Single,
        WireModes::HTTP,
    );
    let w1 = ready(
        &store,
        &objects,
        "rel-1",
        MODEL,
        Role::Single,
        WireModes::HTTP,
    );
    door.apply(LEAST_LOAD_YAML.as_bytes().to_vec(), Format::Yaml)
        .expect("gen 1 applies");
    let mut warmer = ListWarmer::new(Arc::clone(&store), Arc::clone(&objects));

    let (raw_tx, raw_rx) = watch::channel(Arc::new(LoadSnapshot::default()));
    let (dec_tx, mut dec_rx) = watch::channel(Arc::clone(&raw_rx.borrow()));
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut teller = JoinSet::new();
    teller.spawn(tell_engine(
        Arc::clone(&store),
        Arc::clone(&objects),
        LoadFeed(raw_rx, Some(dec_tx)),
        stop_rx,
    ));
    tokio::task::yield_now().await;

    let snap1 = LoadSnapshot::from_loads_for_test(vec![
        (
            "http://rel-0:8000".into(),
            one_rank_load(8_000, 0.1, 1_000.0),
        ),
        ("http://rel-1:8000".into(), one_rank_load(500, 0.1, 1_000.0)),
        ("http://rel-2:8000".into(), one_rank_load(0, 0.1, 1_000.0)),
    ]);
    raw_tx.send_replace(Arc::clone(&snap1));
    timeout(Duration::from_secs(5), dec_rx.changed())
        .await
        .expect("snap1 published")
        .expect("open");
    let published = Arc::clone(&dec_rx.borrow_and_update());

    // Membership join creates a new Members generation; ListWarmer warms and pre-converts it.
    let w2 = ready(
        &store,
        &objects,
        "rel-2",
        MODEL,
        Role::Single,
        WireModes::HTTP,
    );
    assert!(warmer.drain());
    let now = Instant::now();
    let _ = take_on_path_conversions();
    let req = Checked::new(frame_for(MODEL, 1, 1)).expect("valid frame");
    let taken = taken_at(&req, GATEWAY, (now, now), None);
    let mut buffers = FrameBuffers::default();
    let own = Part::default();
    let decision = store
        .deciding(|w| decide(&store, w, &objects, &taken, &mut buffers, &published, &own))
        .expect("decides after join")
        .0;
    assert_eq!(first_target(&decision), Some(w2));
    assert_eq!(
        take_on_path_conversions(),
        (0, 0),
        "new generation warmed by ListWarmer must be pre-converted off-path"
    );

    // Spec reload creates fresh ListCells; states_on + warm_all pre-converts them off-path.
    let gen2_yaml = LEAST_LOAD_YAML
        .replace("ll:", "ll2:")
        .replace("profile: ll", "profile: ll2");
    door.apply(gen2_yaml.as_bytes().to_vec(), Format::Yaml)
        .expect("gen 2 applies");
    timeout(Duration::from_secs(5), dec_rx.changed())
        .await
        .expect("reload publishes pre-converted snapshot")
        .expect("open");
    let _ = dec_rx.borrow_and_update();
    let _ = take_on_path_conversions();
    let req2 = Checked::new(frame_for(MODEL, 2, 2)).expect("valid frame");
    let taken2 = taken_at(&req2, GATEWAY, (now, now), None);
    let decision2 = store
        .deciding(|w| decide(&store, w, &objects, &taken2, &mut buffers, &published, &own))
        .expect("decides after reload")
        .0;
    assert_eq!(first_target(&decision2), Some(w2));
    assert_eq!(
        take_on_path_conversions(),
        (0, 0),
        "reloaded spec generation must be pre-converted off-path"
    );

    // Reload to draw-only power-of-two must never pre-convert whole lists.
    door.apply(POWER_OF_TWO_YAML.as_bytes().to_vec(), Format::Yaml)
        .expect("gen 3 applies");
    let snap2 = LoadSnapshot::from_loads_for_test(vec![
        ("http://rel-0:8000".into(), one_rank_load(10, 0.1, 1_000.0)),
        ("http://rel-1:8000".into(), one_rank_load(0, 0.1, 1_000.0)),
        ("http://rel-2:8000".into(), one_rank_load(20, 0.1, 1_000.0)),
    ]);
    raw_tx.send_replace(Arc::clone(&snap2));
    timeout(
        Duration::from_secs(5),
        dec_rx.wait_for(|s| Arc::ptr_eq(s, &snap2)),
    )
    .await
    .expect("snap2 published")
    .expect("open");
    let gen3 = model_gen(&objects, MODEL);
    let convs = store.deciding(|w| {
        w.front()
            .members_of(objects.lent(&gen3, Role::Single))
            .conversions()
    });
    assert_eq!(
        convs, 0,
        "draw-only power-of-two must perform zero pre-conversions"
    );
    let _ = w1;

    let _ = stop_tx.send(true);
    let _ = teller.join_next().await;
}
