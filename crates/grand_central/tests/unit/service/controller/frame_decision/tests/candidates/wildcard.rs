use smg_worker::UNKNOWN_MODEL_ID;

use super::*;

const SECOND: &str = "model-b";

const NOBODY: &str = "model-nobody";

fn stating(mut frame: proto::DecideRequest, model: &str) -> proto::DecideRequest {
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    model.clone_into(&mut facts.model);
    frame
}

fn singles_named(
    store: &MemoryStore,
    objects: &Objects<Members>,
    frame: impl Fn(u8) -> proto::DecideRequest,
) -> BTreeSet<WorkerId> {
    let now = Instant::now();
    let mut named = BTreeSet::new();
    for n in 1..=64 {
        let answer = served(store, objects, frame(n), GATEWAY, (now, now), None);
        let Decision::Pick(pick) = &answer else {
            panic!("frame {n} is answered no pick: {answer:?}");
        };
        named.extend(pick.targets.as_slice().iter().map(|target| target.id));
    }
    named
}

/// The prefill and decode arrays both follow model order (`PAIRED`, `SECOND`).
fn two_paired_models() -> (
    Arc<MemoryStore>,
    Arc<Objects<Members>>,
    [WorkerId; 2],
    [WorkerId; 2],
) {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(stock_pair_plan())
        .expect("above the unbound start");
    let first = |name: &str, role| side_member(&store, &objects, name, role, None);
    let second = |name: &str, role| ready(&store, &objects, name, SECOND, role, WireModes::HTTP);
    let prefills = [first("p0", Role::Prefill), second("p1", Role::Prefill)];
    let decodes = [first("d0", Role::Decode), second("d1", Role::Decode)];
    (store, objects, prefills, decodes)
}

#[test]
fn a_frame_that_states_the_wildcard_is_decided_over_every_single_worker() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let (firsts, _) = fleet(&store, &objects);
    let second = |name: &str| {
        ready(
            &store,
            &objects,
            name,
            SECOND,
            Role::Single,
            WireModes::NONE,
        )
    };
    let seconds = [second("x0"), second("x1")];
    store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let every: BTreeSet<WorkerId> = firsts.iter().chain(&seconds).copied().collect();
    let unread = |n: u8| frame_for(UNKNOWN_MODEL_ID, n, u64::from(n));
    assert_eq!(singles_named(&store, &objects, unread), every);
    let read = |n: u8| {
        let mut frame = unread(n);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.block_hashes = (1..=8).collect();
        facts.prompt_tokens = 8 * 16;
        frame
    };
    assert_eq!(singles_named(&store, &objects, read), every);
    let named = |model: &'static str| {
        singles_named(&store, &objects, |n| frame_for(model, n, u64::from(n)))
    };
    assert_eq!(named(MODEL), firsts.iter().copied().collect());
    assert_eq!(named(SECOND), BTreeSet::from(seconds));
}

#[test]
fn a_frame_that_states_a_name_nobody_serves_is_shed_over_no_list() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(preset("random", 1))
        .expect("above the unbound start");
    let now = Instant::now();
    let asked = |model: &str| {
        let frame = frame_for(model, 1, 1);
        shed_of(&served(&store, &objects, frame, GATEWAY, (now, now), None))
    };
    let over_none = Some((ShedReason::NoEndpoints, "none"));
    assert_eq!(asked(UNKNOWN_MODEL_ID), over_none, "no worker stands");
    fleet(&store, &objects);
    assert_eq!(asked(NOBODY), over_none, "beside the fleet");
    assert_eq!(
        asked(UNKNOWN_MODEL_ID),
        None,
        "the wildcard names the fleet"
    );
}

#[test]
fn a_pairs_frame_that_states_the_wildcard_is_decided_over_every_side_worker() {
    let (store, objects, prefills, decodes) = two_paired_models();
    let now = Instant::now();
    let named = |model: &str| -> BTreeSet<(WorkerId, WorkerId)> {
        let mut named = BTreeSet::new();
        for n in 1..=64 {
            let frame = stating(at_prefill(n, WireModes::NONE, None), model);
            let answer = served_pair(&store, &objects, frame, GATEWAY, now);
            let Decision::Pick(pick) = &answer else {
                panic!("frame {n} for {model} is answered no pick: {answer:?}");
            };
            let pairs = pairs_of(&answer);
            assert_eq!(pairs.len(), pick.targets.len(), "a decode a target");
            named.extend(pairs);
        }
        named
    };
    let every = prefills
        .iter()
        .flat_map(|&p| decodes.iter().map(move |&d| (p, d)));
    let every: BTreeSet<(WorkerId, WorkerId)> = every.collect();
    assert_eq!(named(UNKNOWN_MODEL_ID), every);
    assert_eq!(named(PAIRED), BTreeSet::from([(prefills[0], decodes[0])]));
    assert_eq!(named(SECOND), BTreeSet::from([(prefills[1], decodes[1])]));
}

#[test]
fn a_decode_call_that_states_the_wildcard_is_decided_over_every_decode() {
    let (store, objects, prefills, decodes) = two_paired_models();
    let now = Instant::now();
    let unread = Arc::new(LoadSnapshot::default());
    let held = prefills[0];
    let named = |model: &str| -> BTreeSet<(WorkerId, WorkerId)> {
        let mut named = BTreeSet::new();
        for n in 1..=32 {
            let frame = stating(at_call(n, LeaseId(1), WireModes::NONE, None), model);
            let (asked, given) = ((GATEWAY, now), (&unread, None));
            let answer = served_call(&store, &objects, frame, asked, (held, None), given);
            let Decision::Pick(pick) = &answer else {
                panic!("call {n} for {model} is answered no pick: {answer:?}");
            };
            let pairs = pairs_of(&answer);
            assert_eq!(pairs.len(), pick.targets.len(), "a decode a target");
            named.extend(pairs);
        }
        named
    };
    let every: BTreeSet<(WorkerId, WorkerId)> = decodes.iter().map(|&d| (held, d)).collect();
    assert_eq!(named(UNKNOWN_MODEL_ID), every);
    assert_eq!(named(PAIRED), BTreeSet::from([(held, decodes[0])]));
}

#[test]
fn first_unfiltered_wildcard_decision_builds_zero_wire_slices() {
    use crate::worker_host::{reach::ListReach, Members};

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let _ = ListReach::take_wire_index_builds();
    let _ = Members::take_staged_reach_misses();
    let http_a = ready(&store, &objects, "a0", MODEL, Role::Single, WireModes::HTTP);
    let grpc_a = ready(&store, &objects, "a1", MODEL, Role::Single, WireModes::GRPC);
    let grpc_b = ready(
        &store,
        &objects,
        "b0",
        SECOND,
        Role::Single,
        WireModes::GRPC,
    );
    assert!(
        ListReach::take_wire_index_builds() >= 1,
        "publication builds model and fleet wire indexes off the request path"
    );
    store
        .apply(preset("random", 1))
        .expect("above the unbound start");

    let model_gen = objects
        .registry()
        .model_generation(MODEL)
        .expect("model generation");
    let model_reach = objects.reach(&model_gen, Role::Single);
    assert!(
        model_reach
            .published_wire_slice(None, WireModes::HTTP)
            .is_some(),
        "per-model generation must pre-build HTTP slice at publication"
    );
    assert!(
        model_reach
            .published_wire_slice(None, WireModes::GRPC)
            .is_some(),
        "per-model generation must pre-build gRPC slice at publication"
    );
    assert_eq!(ListReach::take_wire_index_builds(), 0);

    let fleet = objects.registry().global_generation();
    assert!(!fleet.is_cut(), "ordinary writes leave fleet by_role lazy");
    let now = Instant::now();
    let answer = served(
        &store,
        &objects,
        frame_for(UNKNOWN_MODEL_ID, 1, 1),
        GATEWAY,
        (now, now),
        None,
    );
    assert!(
        matches!(answer, Decision::Pick(_)),
        "unfiltered wildcard must pick from the fleet: {answer:?}"
    );
    let fleet_reach = objects.reach(&fleet, Role::Single);
    assert!(
        fleet_reach
            .published_wire_slice(None, WireModes::HTTP)
            .is_some(),
        "fleet HTTP wire slice must be staged at publication"
    );
    assert!(
        fleet_reach
            .published_wire_slice(None, WireModes::GRPC)
            .is_some(),
        "fleet gRPC wire slice must be staged at publication"
    );
    assert_eq!(
        (
            ListReach::take_wire_index_builds(),
            Members::take_staged_reach_misses(),
            fleet_reach.takes_calls()
        ),
        (0, 0, 0),
        "first unfiltered wildcard decision must build zero wire indexes"
    );

    let with_wires = |n: u8, wires: WireModes| {
        let mut frame = frame_for(UNKNOWN_MODEL_ID, n, u64::from(n));
        frame.constraints = Some(proto::Constraints {
            wire_modes: u32::from(wires.bits()),
            ..proto::Constraints::default()
        });
        frame
    };
    assert_eq!(
        singles_named(&store, &objects, |n| with_wires(n, WireModes::HTTP)),
        BTreeSet::from([http_a])
    );
    assert_eq!(
        singles_named(&store, &objects, |n| with_wires(n, WireModes::GRPC)),
        BTreeSet::from([grpc_a, grpc_b])
    );
    assert_eq!(
        (
            ListReach::take_wire_index_builds(),
            Members::take_staged_reach_misses(),
            fleet_reach.takes_calls()
        ),
        (0, 0, 0),
        "wire-filtered wildcard requests must add zero wire-index builds"
    );

    // Wire-filtered wildcard arriving FIRST on a fresh host-local mixed fleet under a non-ring
    // policy also builds zero wire indexes on the decision thread.
    let local_worker = |name: &str, model: &str, wires: WireModes| {
        let key = format!("http://{name}:8000");
        written_ready(
            &store,
            &objects,
            WorkerFacts {
                key: key.clone(),
                engine: key,
                incarnation: 1,
                role: Role::Single,
                wire_modes: wires,
                models: vec![model.to_owned()],
                dp_size: 1,
                max_running: Some(4),
                reachable_from: Reachability::Gateway(GATEWAY),
                ..WorkerFacts::default()
            },
        )
    };
    let local_http = local_worker("local-http", MODEL, WireModes::HTTP);
    let local_grpc = local_worker("local-grpc", SECOND, WireModes::GRPC);
    let local_fleet = objects.registry().global_generation();
    assert!(
        !local_fleet.is_cut(),
        "local writes leave fleet by_role lazy"
    );
    let _ = ListReach::take_wire_index_builds();
    let _ = Members::take_staged_reach_misses();
    assert_eq!(
        singles_named(&store, &objects, |n| with_wires(n, WireModes::HTTP)),
        BTreeSet::from([http_a, local_http])
    );
    assert_eq!(
        singles_named(&store, &objects, |n| with_wires(n, WireModes::GRPC)),
        BTreeSet::from([grpc_a, grpc_b, local_grpc])
    );
    let local_reach = objects.reach(&local_fleet, Role::Single);
    assert!(local_reach
        .published_wire_slice(Some(GATEWAY), WireModes::HTTP)
        .is_some());
    assert!(local_reach
        .published_wire_slice(Some(GATEWAY), WireModes::GRPC)
        .is_some());
    assert_eq!(
        (
            ListReach::take_wire_index_builds(),
            Members::take_staged_reach_misses(),
            local_reach.takes_calls()
        ),
        (0, 0, 0),
        "first wire-filtered wildcard on mixed host-local fleet must add zero wire-index builds"
    );
}

#[test]
fn concurrent_removal_after_wildcard_generation_acquisition_builds_zero_wire_slices() {
    use crate::{
        service::controller::gateway_places::{Asking, GatewayPlaces, Taken},
        worker_host::{reach::ListReach, Members},
    };

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let _ = ready(
        &store,
        &objects,
        "a-http",
        MODEL,
        Role::Single,
        WireModes::HTTP,
    );
    let _ = ready(
        &store,
        &objects,
        "a-grpc",
        MODEL,
        Role::Single,
        WireModes::GRPC,
    );
    let _ = ready(
        &store,
        &objects,
        "b-grpc",
        SECOND,
        Role::Single,
        WireModes::GRPC,
    );
    let local_worker = |name: &str, model: &str, wires: WireModes| {
        let key = format!("http://{name}:8000");
        written_ready(
            &store,
            &objects,
            WorkerFacts {
                key: key.clone(),
                engine: key,
                incarnation: 1,
                role: Role::Single,
                wire_modes: wires,
                models: vec![model.to_owned()],
                dp_size: 1,
                max_running: Some(4),
                reachable_from: Reachability::Gateway(GATEWAY),
                ..WorkerFacts::default()
            },
        )
    };
    let _ = local_worker("local-http", MODEL, WireModes::HTTP);
    let _ = local_worker("local-grpc", SECOND, WireModes::GRPC);
    let stale_id = ready(
        &store,
        &objects,
        "stale-http",
        "model-c",
        Role::Single,
        WireModes::HTTP,
    );
    let world = store.snapshot();

    // Two wildcard requests acquire the generation before a concurrent removal.
    let (_, first_gen, _, _) = super::super::leaving_then_generation(
        (&store, &world),
        &objects,
        UNKNOWN_MODEL_ID,
        false,
        false,
    );
    let (_, second_gen, _, _) = super::super::leaving_then_generation(
        (&store, &world),
        &objects,
        UNKNOWN_MODEL_ID,
        false,
        false,
    );
    let first_gen = first_gen.expect("fleet generation");
    let second_gen = second_gen.expect("fleet generation");

    let row = objects.read_row(stale_id).expect("stale worker row");
    assert!(objects.remove(&store, row.id, row.revision).is_some());

    let _ = ListReach::take_wire_index_builds();
    let _ = Members::take_staged_reach_misses();
    let mut buffers = GatewayPlaces::default();
    let _ = objects.lent(&first_gen, Role::Single);
    let first_reach = objects.reach(&first_gen, Role::Single);
    let unfiltered = Asking {
        gateway: GATEWAY,
        wires: None,
        subset: None,
    };
    assert!(matches!(
        buffers.taken(first_reach, unfiltered, std::iter::empty()),
        Taken::Held(_)
    ));
    assert_eq!(
        ListReach::take_wire_index_builds(),
        0,
        "unfiltered request after concurrent removal must build zero wire indexes"
    );

    let _ = objects.lent(&second_gen, Role::Single);
    let second_reach = objects.reach(&second_gen, Role::Single);
    let http = Asking {
        gateway: GATEWAY,
        wires: Some(WireModes::HTTP),
        subset: None,
    };
    assert!(matches!(
        buffers.taken(second_reach, http, std::iter::empty()),
        Taken::Held(_)
    ));
    assert_eq!(
        ListReach::take_wire_index_builds(),
        0,
        "wire-filtered request after concurrent removal must build zero wire indexes"
    );
    assert_eq!(
        (
            Members::take_staged_reach_misses(),
            second_reach.takes_calls()
        ),
        (0, 0)
    );
}
