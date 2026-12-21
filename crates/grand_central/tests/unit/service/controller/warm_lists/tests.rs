use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::{
    health::overload::OverloadThresholds,
    load::state::LoadSnapshot,
    registry::{Generation, WorkerRegistry},
    test_support::ready_worker,
    worker::WorkerStatus as ObjectStatus,
    UNKNOWN_MODEL_ID,
};
use tokio::{sync::watch, task::JoinSet};

use super::{warm_generation, ListWarmer};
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
    let answer = wire::decided(id, 1, &decision, None, placed, None);
    (decision, answer.encode)
}

fn stating_controller() -> (Arc<MemoryStore>, Arc<Objects<Members>>, Generations) {
    let store = Arc::new(MemoryStore::new());
    let objects = Arc::new(
        Objects::new(Arc::new(WorkerRegistry::new())).with_overload_thresholds(OVERLOAD_START),
    );
    let catalog = Arc::new(Controller::served_catalog(StageRegistry::builtin()));
    let lag = Lag::new(Duration::ZERO).1;
    let door = Generations::stating(Arc::clone(&store), catalog, Arc::clone(&objects), None, lag);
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

    // Status-only events must trigger zero made_of work on drain.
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
    let event = door
        .standing_sent()
        .expect("leader has standing generation");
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

    // Live async ListWarmer::run task warms new model generations off the deciding thread.
    let (stop_tx, stop_rx) = watch::channel(false);
    let mut tasks = JoinSet::new();
    tasks.spawn(warmer.run(stop_rx));

    ready(
        &store,
        &objects,
        "live0",
        OTHER_MODEL,
        Role::Single,
        WireModes::GRPC,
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
    let door = Generations::stating(Arc::clone(&store), stock(), Arc::clone(&objects), None, lag);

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
