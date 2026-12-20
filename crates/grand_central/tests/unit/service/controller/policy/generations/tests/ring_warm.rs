use std::{
    ptr,
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::{
    health::overload::OverloadThresholds,
    identity::basic::Worker,
    load::state::LoadSnapshot,
    registry::{event::WorkerEvent, WorkerId as ObjectId, WorkerRegistry},
    test_support::{ready_worker, WorkerRegistry as TestRegistry},
    worker::WorkerStatus as ObjectStatus,
};
use tokio::sync::broadcast::Receiver;

use super::{super::Generations, followed, sent, yaml, LEAST_LOAD};
use crate::{
    document::{
        operator::test_support::stock,
        spec::{AppliedSpec, BoundedLoadParams, ConsistentHashParams, PolicySpec, ScoreStage},
    },
    engine::{
        framework::Engine,
        in_process::InProcess,
        records::worker_id,
        view::{fingerprint, FixedFacts, Role, WireModes, WorkerId},
        Members as RegistryMembers,
    },
    policies::consistent_hashing::{Ring, WalkStep},
    service::{
        controller::{
            decision_slots::{
                tests::{frame_for, ready, taken_at, GATEWAY},
                Part,
            },
            frame_decision::{decide, FrameBuffers},
            policy::generations::Lag,
            wire::Checked,
        },
        proto,
    },
    store::{MemoryStore, Registrant, WorkerFacts},
    worker_host::{Members, Objects},
};

const MODEL: &str = "m";

const START: OverloadThresholds = OverloadThresholds {
    waiting_requests: Some(8),
    token_usage: Some(0.8),
};

const CONSISTENT_HASHING: &str = "\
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

const PREFIX_HASH: &str = "\
apiVersion: smg.policy/v1
view:
  routing_key:
    sources:
      - header: x-smg-routing-key
profiles:
  prefix_hash:
    filter: [healthy, not-overloaded, not-tried]
    score:
      - consistent-hash:
          weight: 8.0
          prefix_tokens: 256
          bounded_load:
            factor: 1.25
            abs_margin: 10
      - least-requests
    pick: best
bindings:
  - match: { model: \"*\" }
    profile: prefix_hash
";

const CONSISTENT_HASHING_OVERLOAD_OFF: &str = "\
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
    overload:
      enabled: false
";

const POWER_OF_TWO: &str = "\
apiVersion: smg.policy/v1
profiles:
  power_of_two:
    filter: [healthy, not-overloaded, not-tried]
    score: [least-load]
    pick: power-of-two
bindings:
  - match: { model: \"*\" }
    profile: power_of_two
";

fn stating() -> (Arc<MemoryStore>, Arc<Objects<Members>>, Generations) {
    let store = Arc::new(MemoryStore::new());
    let holder =
        Arc::new(Objects::new(Arc::new(WorkerRegistry::new())).with_overload_thresholds(START));
    let lag = Lag::new(Duration::ZERO).1;
    let door = Generations::stating(Arc::clone(&store), stock(), Arc::clone(&holder), None, lag);
    (store, holder, door)
}

fn register_many(store: &MemoryStore, holder: &Objects<Members>, count: usize) -> Vec<WorkerId> {
    (0..count)
        .map(|i| {
            ready(
                store,
                holder,
                &format!("w{i}"),
                MODEL,
                Role::Single,
                WireModes::GRPC,
            )
        })
        .collect()
}

fn model_gen(holder: &Objects<Members>) -> Arc<Members> {
    holder
        .registry()
        .model_generation(MODEL)
        .expect("the model's generation")
}

fn own_ring_lengths(engine: &Engine) -> Vec<usize> {
    engine
        .own_rings()
        .iter()
        .map(|(_, ring)| ring.read().len())
        .collect()
}

fn own_rings_contain(engine: &Engine, id: WorkerId) -> bool {
    !engine.own_rings().is_empty()
        && engine
            .own_rings()
            .iter()
            .all(|(_, ring)| ring.read().contains(id))
}

fn bounded_ch_spec(generation: u64) -> AppliedSpec {
    let mut doc = PolicySpec::preset("consistent_hashing").expect("consistent_hashing preset");
    doc.generation = generation;
    let profile = doc
        .profiles
        .get_mut("consistent_hashing")
        .expect("preset profile");
    profile.score = vec![ScoreStage::ConsistentHash(ConsistentHashParams {
        bounded_load: Some(BoundedLoadParams::default()),
        ..ConsistentHashParams::default()
    })
    .into()];
    AppliedSpec::validate(&doc).expect("valid bounded consistent_hashing spec")
}

#[test]
fn reloading_into_a_ring_spec_prewarms_the_holders_rings_before_any_decision() {
    let (store, holder, door) = stating();
    register_many(&store, &holder, 8);

    yaml(&door, POWER_OF_TWO).expect("power_of_two applies");
    assert!(
        !model_gen(&holder).has_ring(),
        "non-ring spec must leave model ring unbuilt"
    );
    assert!(
        !holder.registry().global_generation().has_ring(),
        "non-ring spec must leave fleet ring unbuilt"
    );

    yaml(&door, LEAST_LOAD).expect("least_load applies");
    assert!(
        !model_gen(&holder).has_ring(),
        "reloading to another non-ring spec must not build a ring"
    );

    yaml(&door, CONSISTENT_HASHING).expect("consistent_hashing applies");
    let after = model_gen(&holder);
    let global = holder.registry().global_generation();
    assert!(
        after.has_ring(),
        "model ring must be pre-warmed immediately after reloading into consistent_hashing"
    );
    assert!(
        global.has_ring(),
        "fleet ring must be pre-warmed immediately after reloading into consistent_hashing"
    );
    let first: *const _ = holder.ring(&after, MODEL);
    let again: *const _ = holder.ring(&after, MODEL);
    assert!(ptr::eq(first, again), "pre-warmed ring is reused directly");
}

#[test]
fn reloading_into_prefix_hash_or_flipping_overload_keeps_holder_rings_warm() {
    let (store, holder, door) = stating();
    register_many(&store, &holder, 4);

    yaml(&door, POWER_OF_TWO).expect("power_of_two applies");
    yaml(&door, PREFIX_HASH).expect("prefix_hash applies");
    assert!(
        model_gen(&holder).has_ring(),
        "prefix_hash reload must pre-warm the model ring"
    );

    yaml(&door, CONSISTENT_HASHING_OVERLOAD_OFF).expect("overload-off consistent_hashing applies");
    assert!(
        model_gen(&holder).has_ring(),
        "flipping overload.enabled during reload into consistent_hashing must keep model ring warm"
    );
    assert!(
        holder.registry().global_generation().has_ring(),
        "flipping overload.enabled during reload into consistent_hashing must keep fleet ring warm"
    );
}

#[test]
fn a_standby_following_a_ring_generation_prewarms_its_holder_rings() {
    let (leader_store, leader_holder, leader) = stating();
    register_many(&leader_store, &leader_holder, 4);
    yaml(&leader, POWER_OF_TWO).expect("leader power_of_two");
    yaml(&leader, CONSISTENT_HASHING).expect("leader consistent_hashing");

    let (standby_store, standby_holder, standby) = stating();
    register_many(&standby_store, &standby_holder, 4);
    assert!(!model_gen(&standby_holder).has_ring());

    let event = sent(&leader);
    followed(&standby, &event).expect("standby follows consistent_hashing");
    assert!(
        model_gen(&standby_holder).has_ring(),
        "standby must pre-warm its model ring when following a ring generation"
    );
    assert!(
        standby_holder.registry().global_generation().has_ring(),
        "standby must pre-warm its fleet ring when following a ring generation"
    );
}

#[test]
fn reloading_into_consistent_hashing_preseeds_own_ring_in_memory_store() {
    let (store, holder, door) = stating();
    let ids = register_many(&store, &holder, 8);
    yaml(&door, LEAST_LOAD).expect("least_load applies");
    assert!(own_ring_lengths(store.snapshot().spec().engine()).is_empty());

    yaml(&door, CONSISTENT_HASHING).expect("consistent_hashing applies");
    let gen2 = store.snapshot();
    assert_eq!(
        own_ring_lengths(gen2.spec().engine()),
        vec![ids.len()],
        "own ring must be pre-seeded immediately after MemoryStore apply"
    );
    for &id in &ids {
        assert!(
            own_rings_contain(gen2.spec().engine(), id),
            "worker {id:?} must already stand in the pre-seeded own ring"
        );
    }

    let mut unchanged = PolicySpec::preset("consistent_hashing").expect("preset");
    unchanged.generation = 3;
    store
        .apply(AppliedSpec::validate(&unchanged).expect("valid"))
        .expect("gen 3 applies");
    assert_eq!(
        own_ring_lengths(store.snapshot().spec().engine()),
        vec![ids.len()],
        "kept consistent_hashing profile keeps its pre-seeded ring"
    );

    store
        .apply(bounded_ch_spec(4))
        .expect("changed bounded consistent_hashing applies");
    let gen4 = store.snapshot();
    assert_eq!(
        own_ring_lengths(gen4.spec().engine()),
        vec![ids.len()],
        "rebuilt consistent_hashing profile is pre-seeded before publication"
    );

    let mut reference = Ring::new();
    for (i, &id) in ids.iter().enumerate() {
        let url = format!("http://w{i}:8000");
        reference.add(id, fingerprint(url.as_bytes()) as u32);
    }
    let key = fingerprint(b"session-key-2");
    let expected = reference
        .walk(key, |member| WalkStep::Take(reference.member_id(member)))
        .flatten();
    let now = Instant::now();
    let mut buffers = FrameBuffers::default();
    let loads = Arc::new(LoadSnapshot::default());
    let own = Part::default();
    let mut frame = frame_for(MODEL, 2, 2);
    frame.facts.as_mut().expect("frame has facts").session_key = Some(proto::Identity {
        form: Some(proto::identity::Form::Plain("session-key-2".to_owned())),
    });
    let request = Checked::new(frame).expect("valid frame");
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let decided = store
        .deciding(|world| decide(&store, world, &holder, &taken, &mut buffers, &loads, &own))
        .expect("engine decides")
        .0;
    let picked = decided.pick().and_then(|p| p.targets.first().map(|t| t.id));
    assert_eq!(picked, expected, "pre-seeded ring matches fresh ring owner");
}

#[test]
fn reloading_into_consistent_hashing_preseeds_own_ring_in_process_with_stated_ids() {
    struct OverriddenHost {
        registry: Arc<TestRegistry>,
    }
    impl RegistryMembers for OverriddenHost {
        fn events(&self) -> Receiver<WorkerEvent> {
            self.registry.subscribe_events()
        }
        fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
            self.registry.get_all_with_ids()
        }
        fn facts_of(&self, worker: &Arc<dyn Worker>) -> FixedFacts {
            let addr = worker_id(worker.as_ref());
            FixedFacts {
                id: Some(WorkerId(addr.0 ^ 0x55aa_55aa)),
                ..FixedFacts::default()
            }
        }
    }

    let registry: Arc<TestRegistry> = Arc::new(TestRegistry::new());
    let mut expected_ids = Vec::with_capacity(6);
    let mut reference = Ring::new();
    for i in 0..6 {
        let url = format!("http://p{i}:8000");
        let w: Arc<dyn Worker> = ready_worker(&url, MODEL);
        w.set_status(ObjectStatus::Ready);
        let addr = worker_id(w.as_ref());
        let id = WorkerId(addr.0 ^ 0x55aa_55aa);
        reference.add(id, addr.0 as u32);
        expected_ids.push(id);
        registry.register(w).expect("register");
    }

    let mut ll = PolicySpec::preset("least_load").expect("least_load");
    ll.generation = 1;
    let engine = InProcess::new(AppliedSpec::validate(&ll).expect("valid"));
    engine.set_registry(Arc::new(OverriddenHost {
        registry: Arc::clone(&registry),
    }));

    engine.apply(bounded_ch_spec(2)).expect("apply");
    let spec = engine.spec();
    assert_eq!(
        own_ring_lengths(spec.engine()),
        vec![expected_ids.len()],
        "InProcess::apply must pre-seed own ring from standing registry"
    );
    for &id in &expected_ids {
        assert!(
            own_rings_contain(spec.engine(), id),
            "stated id {id:?} must be in pre-seeded ring"
        );
    }
    let key = 42_u64;
    let expected_owner = reference
        .walk(key, |member| WalkStep::Take(reference.member_id(member)))
        .flatten();
    let ring = spec.engine().own_rings()[0].1.read();
    let seeded_owner = ring
        .walk(key, |member| WalkStep::Take(ring.member_id(member)))
        .flatten();
    assert_eq!(
        seeded_owner, expected_owner,
        "pre-seeded ring keys by address fingerprint with stated id"
    );
}

#[test]
fn sync_new_rings_reconciles_leavers_and_joiners_before_publication() {
    let store = Arc::new(MemoryStore::new());
    let holder = Arc::new(Objects::new(Arc::new(WorkerRegistry::new())));
    let mut ids = register_many(&store, &holder, 4);
    let spec = bounded_ch_spec(1);
    let now = Instant::now();
    let ghost = WorkerId(0xdead_beef);
    let stale = vec![
        (ids[0], fingerprint(b"http://w0:8000") as u32),
        (ids[1], fingerprint(b"http://w1:8000") as u32),
        (ids[2], fingerprint(b"http://w2:8000") as u32),
        (ghost, 0x1234),
    ];
    spec.engine().warm_new_rings(&stale, now);
    assert!(own_rings_contain(spec.engine(), ghost));
    assert!(!own_rings_contain(spec.engine(), ids[3]));

    let rev = holder.told_row(&store, ids[1]).expect("w1 row").revision;
    assert!(holder.remove(&store, ids[1], rev).is_some());
    let w4_facts = WorkerFacts {
        key: "http://w4:8000".to_owned(),
        engine: "http://w4:8000".to_owned(),
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    };
    let w4 = holder
        .upsert(&store, w4_facts, Registrant::Control)
        .expect("upsert w4")
        .id();
    ids.remove(1);
    ids.push(w4);

    store.apply(spec).expect("apply reconciles stale pre-warm");
    let standing = store.snapshot();
    assert_eq!(own_ring_lengths(standing.spec().engine()), vec![4]);
    assert!(!own_rings_contain(standing.spec().engine(), ghost));
    for id in ids {
        assert!(own_rings_contain(standing.spec().engine(), id));
    }
}
