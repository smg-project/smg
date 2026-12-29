use std::{
    cell::RefCell,
    ptr,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, Arc,
    },
    thread,
    time::{Duration, Instant},
};

use smg_worker::{
    health::overload::OverloadThresholds,
    load::state::LoadSnapshot,
    registry::{Generation, WorkerRegistry},
    UNKNOWN_MODEL_ID,
};

use super::{super::Generations, followed, sent, yaml, LEAST_LOAD};
use crate::{
    document::operator::{test_support::stock, SpecRejected},
    engine::view::{Role, WireModes, WorkerId},
    policies::consistent_hashing::LentRing,
    service::{
        controller::{
            decision_slots::{
                tests::{frame_for, ready, taken_at, written_ready, GATEWAY},
                Part,
            },
            frame_decision::{decide, FrameBuffers},
            policy::generations::Lag,
            wire::Checked,
        },
        proto,
    },
    store::{memory::seam, MemoryStore, Overload, WorkerFacts},
    worker_host::{Members, Objects},
};

const MODEL: &str = "m";
const SECOND_MODEL: &str = "m2";

trait RingCheck {
    fn has_ring(&self) -> bool;
}

impl RingCheck for Members {
    fn has_ring(&self) -> bool {
        self.ring_weak().is_some()
    }
}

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

thread_local! {
    static OUTSIDE_WARM: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

pub(super) fn after_outside_warm() {
    if let Some(hook) = OUTSIDE_WARM.with(|slot| slot.borrow_mut().take()) {
        hook();
    }
}

pub(super) fn on_outside_warm(hook: impl FnOnce() + 'static) {
    OUTSIDE_WARM.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

fn stating() -> (Arc<MemoryStore>, Arc<Objects<Members>>, Generations) {
    let store = Arc::new(MemoryStore::new());
    let holder =
        Arc::new(Objects::new(Arc::new(WorkerRegistry::new())).with_overload_thresholds(START));
    let lag = Lag::new(Duration::ZERO).1;
    let door = Generations::stating(
        Arc::clone(&store),
        stock(),
        Arc::clone(&holder),
        None,
        lag,
        None,
    );
    (store, holder, door)
}

fn register_on(
    store: &MemoryStore,
    holder: &Objects<Members>,
    prefix: &str,
    model: &str,
    count: usize,
) -> Vec<WorkerId> {
    (0..count)
        .map(|i| {
            ready(
                store,
                holder,
                &format!("{prefix}{i}"),
                model,
                Role::Single,
                WireModes::GRPC,
            )
        })
        .collect()
}

fn model_gen(holder: &Objects<Members>, model: &str) -> Arc<Members> {
    holder
        .registry()
        .model_generation(model)
        .expect("the model's generation")
}

fn walk_ids(ring: &dyn LentRing, position: u64) -> Vec<WorkerId> {
    let mut ids = Vec::new();
    ring.walk_ids(position, &mut |id| {
        ids.push(id);
        false
    });
    ids
}

#[test]
fn reloading_into_a_ring_spec_prewarms_the_holders_rings_before_any_decision() {
    let (store, holder, door) = stating();
    register_on(&store, &holder, "w", MODEL, 8);

    yaml(&door, POWER_OF_TWO).expect("power_of_two applies");
    assert!(
        !model_gen(&holder, MODEL).has_ring(),
        "non-ring spec must leave model ring unbuilt"
    );
    assert!(
        !holder.registry().global_generation().has_ring(),
        "non-ring spec must leave fleet ring unbuilt"
    );

    yaml(&door, LEAST_LOAD).expect("least_load applies");
    assert!(
        !model_gen(&holder, MODEL).has_ring(),
        "reloading to another non-ring spec must not build a ring"
    );

    yaml(&door, CONSISTENT_HASHING).expect("consistent_hashing applies");
    let after = model_gen(&holder, MODEL);
    let global = holder.registry().global_generation();
    assert!(
        after.has_ring(),
        "model ring must be pre-warmed immediately after reloading into consistent_hashing"
    );
    assert!(
        global.has_ring(),
        "fleet ring must be pre-warmed immediately after reloading into consistent_hashing"
    );
    let model_ring = holder.ring(&after, MODEL);
    let global_ring = holder.ring(&global, UNKNOWN_MODEL_ID);
    assert!(
        ptr::eq(model_ring, global_ring),
        "single-model fleet shares the warmed ring between model and global generations"
    );

    let position = model_ring.position("session-key-2");
    let expected = walk_ids(model_ring, position).first().copied();
    let now = Instant::now();
    let mut buffers = FrameBuffers::default();
    let loads = Arc::new(LoadSnapshot::default());
    let own = Part::default();
    let mut frame = frame_for(MODEL, 2, 2);
    let facts = frame.facts.as_mut().expect("frame has facts");
    facts.session_key = Some(proto::Identity {
        form: Some(proto::identity::Form::Plain("session-key-2".to_owned())),
    });
    facts.ring_positions = vec![position];
    let request = Checked::new(frame).expect("valid frame");
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let decided = store
        .deciding(|world| decide(&store, world, &holder, &taken, &mut buffers, &loads, &own))
        .expect("engine decides")
        .0;
    let picked = decided.pick().and_then(|p| p.targets.first().map(|t| t.id));
    assert_eq!(picked, expected, "pre-warmed lent ring picks exact owner");
}

#[test]
fn reloading_into_prefix_hash_prewarms_the_holders_rings() {
    let (store, holder, door) = stating();
    register_on(&store, &holder, "w", MODEL, 4);

    yaml(&door, POWER_OF_TWO).expect("power_of_two applies");
    yaml(&door, PREFIX_HASH).expect("prefix_hash applies");
    assert!(
        model_gen(&holder, MODEL).has_ring(),
        "prefix_hash reload must pre-warm the model ring"
    );
    assert!(
        holder.registry().global_generation().has_ring(),
        "prefix_hash reload must pre-warm the fleet ring"
    );
}

#[test]
fn a_standby_following_a_ring_generation_prewarms_its_holder_rings() {
    let (leader_store, leader_holder, leader) = stating();
    register_on(&leader_store, &leader_holder, "w", MODEL, 4);
    yaml(&leader, POWER_OF_TWO).expect("leader power_of_two");
    yaml(&leader, CONSISTENT_HASHING).expect("leader consistent_hashing");

    let (standby_store, standby_holder, standby) = stating();
    register_on(&standby_store, &standby_holder, "w", MODEL, 4);
    assert!(!model_gen(&standby_holder, MODEL).has_ring());

    let event = sent(&leader);
    followed(&standby, &event).expect("standby follows consistent_hashing");
    assert!(
        model_gen(&standby_holder, MODEL).has_ring(),
        "standby must pre-warm its model ring when following a ring generation"
    );
    assert!(
        standby_holder.registry().global_generation().has_ring(),
        "standby must pre-warm its fleet ring when following a ring generation"
    );
}

#[test]
fn concurrent_worker_join_between_outside_warm_and_publish_leaves_no_cold_generation() {
    let (store, holder, door) = stating();
    let initial = register_on(&store, &holder, "w", MODEL, 4);
    yaml(&door, POWER_OF_TWO).expect("power_of_two applies");

    let join_store = Arc::clone(&store);
    let join_holder = Arc::clone(&holder);
    let joined = Arc::new(AtomicBool::new(false));
    let joined_hook = Arc::clone(&joined);
    let joined_id = Arc::new(parking_lot::Mutex::new(None));
    let joined_id_hook = Arc::clone(&joined_id);
    on_outside_warm(move || {
        let id = ready(
            &join_store,
            &join_holder,
            "w_race",
            MODEL,
            Role::Single,
            WireModes::GRPC,
        );
        assert!(
            !model_gen(&join_holder, MODEL).has_ring(),
            "racing join replaces the outside-warmed model generation with a cold one"
        );
        assert!(
            !join_holder.registry().global_generation().has_ring(),
            "racing join replaces the outside-warmed fleet generation with a cold one"
        );
        *joined_id_hook.lock() = Some(id);
        joined_hook.store(true, Ordering::SeqCst);
    });

    let turn_holder = Arc::clone(&holder);
    let seen_before_swap = Arc::new(AtomicBool::new(false));
    let seen_hook = Arc::clone(&seen_before_swap);
    let probe_id = initial[0];
    let probe_done = Arc::new(parking_lot::Mutex::new(None));
    let probe_done_hook = Arc::clone(&probe_done);
    seam::on_turn(move || {
        let m = model_gen(&turn_holder, MODEL);
        let g = turn_holder.registry().global_generation();
        assert_eq!(m.members().len(), 5, "racing joiner present before swap");
        assert_eq!(g.members().len(), 5, "racing joiner present in fleet");
        assert!(
            m.has_ring(),
            "model generation must be re-warmed under Objects::turn before publish"
        );
        assert!(
            g.has_ring(),
            "fleet generation must be re-warmed under Objects::turn before publish"
        );
        let (entered_tx, entered_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let h = Arc::clone(&turn_holder);
        let worker = thread::spawn(move || {
            let _ = entered_tx.send(());
            let row = h.read_row(probe_id);
            let _ = done_tx.send(row.is_some());
        });
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("probe thread started");
        assert!(
            done_rx.recv_timeout(Duration::from_millis(25)).is_err(),
            "Objects::turn must stay held across store publication"
        );
        *probe_done_hook.lock() = Some((worker, done_rx));
        seen_hook.store(true, Ordering::SeqCst);
    });

    yaml(&door, CONSISTENT_HASHING).expect("consistent_hashing applies");
    assert!(joined.load(Ordering::SeqCst), "outside-warm hook ran");
    assert!(
        seen_before_swap.load(Ordering::SeqCst),
        "store publication seam ran"
    );
    let (worker, done_rx) = probe_done
        .lock()
        .take()
        .expect("probe thread spawned during publish");
    assert!(
        done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("probe thread unblocks once Objects::turn drops"),
        "read_row finds standing worker after turn releases"
    );
    worker.join().expect("probe thread finishes");

    let w_race = joined_id.lock().expect("racing joiner id");
    let final_m = model_gen(&holder, MODEL);
    let final_g = holder.registry().global_generation();
    assert!(final_m.has_ring());
    assert!(final_g.has_ring());
    assert!(
        ptr::eq(
            holder.ring(&final_m, MODEL),
            holder.ring(&final_g, UNKNOWN_MODEL_ID),
        ),
        "single-model racing join must share the re-warmed fleet ring"
    );
    let walked = walk_ids(holder.ring(&final_m, MODEL), 0);
    assert_eq!(walked.len(), 5);
    assert!(
        walked.contains(&w_race),
        "pre-warmed ring includes the racing joiner"
    );
}

#[test]
fn overload_switch_flip_keeps_every_replacement_generation_ring_warm() {
    let (store, holder, door) = stating();
    let m1_ids = register_on(&store, &holder, "w", MODEL, 4);
    let m2_ids = register_on(&store, &holder, "x", SECOND_MODEL, 2);

    yaml(&door, CONSISTENT_HASHING).expect("consistent_hashing applies");
    let m1_before = model_gen(&holder, MODEL);
    let m2_before = model_gen(&holder, SECOND_MODEL);
    let fleet_before = holder.registry().global_generation();
    assert!(m1_before.has_ring());
    assert!(m2_before.has_ring());
    assert!(fleet_before.has_ring());
    let m1_ring_before = holder.ring(&m1_before, MODEL) as *const _;
    let m2_ring_before = holder.ring(&m2_before, SECOND_MODEL) as *const _;
    let fleet_ring_before = holder.ring(&fleet_before, UNKNOWN_MODEL_ID) as *const _;

    let _ = Members::take_ring_counts();
    let seen_fleet = parking_lot::Mutex::new(Vec::new());
    let laid = holder.state_overload_switch(&store, false, &|| {
        let m1 = model_gen(&holder, MODEL);
        let m2 = model_gen(&holder, SECOND_MODEL);
        let fleet = holder.registry().global_generation();
        assert!(
            m1.has_ring(),
            "intermediate model m replacement generation must already have a warm ring before publication"
        );
        assert!(
            m2.has_ring(),
            "intermediate model m2 replacement generation must already have a warm ring before publication"
        );
        assert!(
            fleet.has_ring(),
            "intermediate fleet replacement generation must already have a warm ring before publication"
        );
        assert!(
            ptr::eq(holder.ring(&m1, MODEL), m1_ring_before),
            "intermediate model m replacement must reuse its staged ring"
        );
        assert!(
            ptr::eq(holder.ring(&m2, SECOND_MODEL), m2_ring_before),
            "intermediate model m2 replacement must reuse its staged ring"
        );
        assert!(
            ptr::eq(holder.ring(&fleet, UNKNOWN_MODEL_ID), fleet_ring_before),
            "intermediate fleet replacement must reuse its staged ring"
        );
        let mut seen = seen_fleet.lock();
        if !seen.iter().any(|prev| Arc::ptr_eq(prev, &fleet)) {
            seen.push(fleet);
        }
        true
    });
    let [carried_points, workers_hashed, _] = Members::take_ring_counts();
    assert_eq!(
        (carried_points, workers_hashed),
        (0, 0),
        "threshold-only overload flip must reuse per-model and fleet rings with zero point scans"
    );
    assert_eq!(laid, 6);
    assert_eq!(
        seen_fleet.lock().len(),
        6,
        "checked every intermediate fleet replacement generation"
    );

    let m1_gen = model_gen(&holder, MODEL);
    let m2_gen = model_gen(&holder, SECOND_MODEL);
    let fleet_gen = holder.registry().global_generation();
    let m1_walk = walk_ids(holder.ring(&m1_gen, MODEL), 0);
    let m2_walk = walk_ids(holder.ring(&m2_gen, SECOND_MODEL), 0);
    let fleet_walk = walk_ids(holder.ring(&fleet_gen, UNKNOWN_MODEL_ID), 0);
    assert_eq!(m1_walk.len(), m1_ids.len());
    assert!(m1_ids.iter().all(|id| m1_walk.contains(id)));
    assert!(m2_ids.iter().all(|id| !m1_walk.contains(id)));
    assert_eq!(m2_walk.len(), m2_ids.len());
    assert!(m2_ids.iter().all(|id| m2_walk.contains(id)));
    assert!(m1_ids.iter().all(|id| !m2_walk.contains(id)));
    assert_eq!(fleet_walk.len(), m1_ids.len() + m2_ids.len());

    yaml(&door, POWER_OF_TWO).expect("non-ring overload-on applies");
    assert!(
        !holder.registry().global_generation().has_ring(),
        "non-ring overload-switch flip must keep fleet generation lazy"
    );

    let stop = Arc::new(AtomicBool::new(false));
    let cold = Arc::new(AtomicUsize::new(0));
    let reader_stop = Arc::clone(&stop);
    let reader_cold = Arc::clone(&cold);
    let reader_store = Arc::clone(&store);
    let reader_holder = Arc::clone(&holder);
    let reader = thread::spawn(move || {
        while !reader_stop.load(Ordering::Relaxed) {
            if reader_store.snapshot().spec().needs().ring
                && (!model_gen(&reader_holder, MODEL).has_ring()
                    || !model_gen(&reader_holder, SECOND_MODEL).has_ring()
                    || !reader_holder.registry().global_generation().has_ring())
            {
                reader_cold.fetch_add(1, Ordering::Relaxed);
            }
            thread::yield_now();
        }
    });

    yaml(&door, CONSISTENT_HASHING_OVERLOAD_OFF).expect("overload-off consistent_hashing applies");
    yaml(&door, CONSISTENT_HASHING).expect("overload-on consistent_hashing applies");
    stop.store(true, Ordering::Relaxed);
    reader.join().expect("reader finishes");
    assert_eq!(
        cold.load(Ordering::Relaxed),
        0,
        "concurrent reader must observe zero cold generations across overload-switch flips"
    );
    assert!(model_gen(&holder, MODEL).has_ring());
    assert!(model_gen(&holder, SECOND_MODEL).has_ring());
    assert!(holder.registry().global_generation().has_ring());

    let (single_store, single_holder, single_door) = stating();
    register_on(&single_store, &single_holder, "s", MODEL, 4);
    yaml(&single_door, POWER_OF_TWO).expect("single power_of_two");
    yaml(&single_door, CONSISTENT_HASHING_OVERLOAD_OFF).expect("single overload-off ring");
    let sm = model_gen(&single_holder, MODEL);
    let sg = single_holder.registry().global_generation();
    assert!(sm.has_ring() && sg.has_ring());
    assert!(
        ptr::eq(
            single_holder.ring(&sm, MODEL),
            single_holder.ring(&sg, UNKNOWN_MODEL_ID),
        ),
        "single-model overload flip carries the shared ring without duplicating points"
    );
}

#[test]
fn deciding_thread_cold_ring_after_same_size_replacement_skips_same_workers() {
    let (store, holder, door) = stating();
    let initial = register_on(&store, &holder, "w", MODEL, 4);
    yaml(&door, CONSISTENT_HASHING).expect("consistent_hashing applies");
    assert!(model_gen(&holder, MODEL).has_ring());

    let replaced = written_ready(
        &store,
        &holder,
        WorkerFacts {
            key: "http://w0:8000".to_owned(),
            engine: "http://w0:8000".to_owned(),
            incarnation: 2,
            role: Role::Single,
            wire_modes: WireModes::GRPC,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            max_running: Some(4),
            ..WorkerFacts::default()
        },
    );
    assert_ne!(
        replaced, initial[0],
        "new incarnation assigns a new WorkerId"
    );
    let cold = model_gen(&holder, MODEL);
    assert_eq!(cold.members().len(), 4);
    assert!(!cold.has_ring(), "ordinary replacement leaves ring cold");

    let _ = Members::take_ring_counts();
    let ring = holder.ring(&cold, MODEL);
    let [_, _, same_workers_calls] = Members::take_ring_counts();
    assert_eq!(
        same_workers_calls, 0,
        "deciding-thread cold ring build must not run same_workers before over"
    );
    let walked = walk_ids(ring, 0);
    assert!(walked.contains(&replaced));
    assert!(!walked.contains(&initial[0]));
}

#[test]
fn cold_reload_with_many_single_worker_models_avoids_fleet_point_scans() {
    let (store, holder, door) = stating();
    let mut ids = Vec::new();
    for i in 0..20 {
        let model = format!("solo-{i}");
        let id = ready(
            &store,
            &holder,
            &format!("solo-w{i}"),
            &model,
            Role::Single,
            WireModes::GRPC,
        );
        ids.push((model, id));
    }
    yaml(&door, POWER_OF_TWO).expect("power_of_two applies");

    let _ = Members::take_ring_counts();
    yaml(&door, CONSISTENT_HASHING).expect("consistent_hashing applies");
    let [carried_points, workers_hashed, _] = Members::take_ring_counts();
    assert_eq!(
        carried_points, 0,
        "cold subset warm must build subsets independently instead of scanning fleet ring per model"
    );
    assert_eq!(
        workers_hashed, 40,
        "cold subset warm hashes 20 fleet workers and 20 single-worker subsets linearly"
    );
    for (model, id) in &ids {
        let m = model_gen(&holder, model);
        assert!(m.has_ring(), "model {model} must be pre-warmed");
        assert_eq!(walk_ids(holder.ring(&m, model), 0), vec![*id]);
    }
}

#[test]
fn stale_generation_claim_skips_ring_warming() {
    let (store, holder, door) = stating();
    register_on(&store, &holder, "w", MODEL, 4);
    yaml(&door, POWER_OF_TWO).expect("gen 1 power_of_two applies");
    yaml(&door, LEAST_LOAD).expect("gen 2 least_load applies");
    assert!(!model_gen(&holder, MODEL).has_ring());
    assert!(!holder.registry().global_generation().has_ring());

    let stale = format!(
        "apiVersion: smg.policy/v1\ngeneration: 1\n{}",
        CONSISTENT_HASHING
            .strip_prefix("apiVersion: smg.policy/v1\n")
            .expect("header")
    );
    let err = yaml(&door, stale).expect_err("stale explicit generation must be rejected");
    assert!(
        matches!(err, SpecRejected::Stale(_)),
        "expected Stale, got {err:?}"
    );
    assert!(
        !model_gen(&holder, MODEL).has_ring(),
        "stale claim must not warm the running non-ring model generation"
    );
    assert!(
        !holder.registry().global_generation().has_ring(),
        "stale claim must not warm the running non-ring fleet generation"
    );
}

#[test]
fn mixed_untagged_and_tagged_reload_keeps_fleet_carry_entry() {
    let (store, holder, door) = stating();
    register_on(&store, &holder, "tagged", MODEL, 6);
    for i in 0..2 {
        let key = format!("http://untagged{i}:8000");
        written_ready(
            &store,
            &holder,
            WorkerFacts {
                key: key.clone(),
                engine: key,
                incarnation: 1,
                role: Role::Single,
                wire_modes: WireModes::GRPC,
                models: Vec::new(),
                dp_size: 1,
                max_running: Some(4),
                ..WorkerFacts::default()
            },
        );
    }

    yaml(&door, CONSISTENT_HASHING).expect("consistent_hashing applies");
    assert!(holder.registry().global_generation().has_ring());
    assert!(model_gen(&holder, MODEL).has_ring());

    ready(
        &store,
        &holder,
        "tagged-new",
        MODEL,
        Role::Single,
        WireModes::GRPC,
    );
    let global = holder.registry().global_generation();
    assert_eq!(global.members().len(), 9);
    assert!(!global.has_ring());

    let _ = Members::take_ring_counts();
    let _ = holder.ring(&global, UNKNOWN_MODEL_ID);
    let [_, workers_hashed, _] = Members::take_ring_counts();
    assert_eq!(
        workers_hashed, 1,
        "fleet ring carry must keep all 8 prior workers instead of being overwritten by untagged subset"
    );
}

#[test]
fn reload_with_more_than_eight_models_preserves_hot_entries_and_fleet_carry() {
    let (store, holder, door) = stating();
    for i in 0..12 {
        let model = format!("m{i}");
        register_on(&store, &holder, &format!("w{i}_"), &model, 2);
    }

    let hot = model_gen(&holder, "m0");
    let _ = holder.ring(&hot, "m0");
    assert!(holder.ring_cache_contains("m0"));

    yaml(&door, CONSISTENT_HASHING).expect("consistent_hashing applies");
    for i in 0..12 {
        assert!(model_gen(&holder, &format!("m{i}")).has_ring());
    }
    assert!(
        holder.ring_cache_contains("m0"),
        "pre-existing hot model entry must not be evicted by warm_rings"
    );
    assert!(
        holder.ring_cache_contains(UNKNOWN_MODEL_ID),
        "fleet ring carry entry must stay reachable after warming > 8 models"
    );

    ready(
        &store,
        &holder,
        "w0_extra",
        "m0",
        Role::Single,
        WireModes::GRPC,
    );
    let _ = Members::take_ring_counts();
    let _ = holder.ring(&model_gen(&holder, "m0"), "m0");
    let [carried_hot, hashed_hot, _] = Members::take_ring_counts();
    assert_eq!(hashed_hot, 1, "hot model only hashes its joiner");
    assert_eq!(
        carried_hot,
        2 * 150,
        "hot model carries from its own 2-worker entry, not the 24-worker fleet"
    );

    let uncached = (1..12)
        .map(|i| format!("m{i}"))
        .find(|m| !holder.ring_cache_contains(m))
        .expect("with 12 models and cap 8, at least one model is outside the LRU");
    ready(
        &store,
        &holder,
        "uncached_extra",
        &uncached,
        Role::Single,
        WireModes::GRPC,
    );
    let _ = Members::take_ring_counts();
    let _ = holder.ring(&model_gen(&holder, &uncached), &uncached);
    let [carried_uncached, hashed_uncached, _] = Members::take_ring_counts();
    assert_eq!(
        carried_uncached, 0,
        "named-model cache miss on deciding thread must not scan the cached fleet ring"
    );
    assert_eq!(
        hashed_uncached, 3,
        "named-model cache miss on deciding thread hashes its own 3 members directly"
    );

    let global = holder.registry().global_generation();
    let _ = Members::take_ring_counts();
    let _ = holder.ring(&global, UNKNOWN_MODEL_ID);
    let [_, hashed_global, _] = Members::take_ring_counts();
    assert_eq!(
        hashed_global, 2,
        "fleet carry entry still carries all 24 prior workers and hashes only the 2 joiners"
    );
}

#[test]
fn overload_switch_flip_warms_newly_indexed_refreshed_model_cards() {
    let (store, holder, door) = stating();
    let ids = register_on(&store, &holder, "w", MODEL, 4);
    yaml(&door, CONSISTENT_HASHING).expect("consistent_hashing applies");

    let registry = holder.registry();
    let card = openai_protocol::model_card::ModelCard::new;
    for name in ["w0", "w1"] {
        let object = registry
            .get_id_by_url(&format!("http://{name}:8000"))
            .expect("registered object");
        let worker = registry.get(&object).expect("registered worker");
        assert!(registry.refresh_models(&worker, vec![card(MODEL), card("added"), card("added2")]));
    }

    let seen_added = parking_lot::Mutex::new(Vec::new());
    let laid = holder.state_overload_switch(&store, false, &|| {
        if let Some(added) = registry.model_generation("added") {
            let added2 = model_gen(&holder, "added2");
            assert!(
                added.has_ring(),
                "newly indexed refreshed model generation must be warmed before publication"
            );
            assert!(
                added2.has_ring(),
                "sibling refreshed model generation must be warmed before publication"
            );
            assert!(
                ptr::eq(holder.ring(&added, "added"), holder.ring(&added2, "added2")),
                "sibling refreshed models with identical membership share one staged ring"
            );
            seen_added.lock().push(added.members().len());
        }
        true
    });
    assert_eq!(laid, 4);
    let seen = seen_added.lock();
    assert!(
        seen.contains(&1) && seen.contains(&2),
        "must observe both 1-worker intermediate and 2-worker final refreshed generations: {seen:?}"
    );
    drop(seen);

    let added = model_gen(&holder, "added");
    let added2 = model_gen(&holder, "added2");
    assert_eq!(added.members().len(), 2);
    assert!(added.has_ring() && added2.has_ring());
    assert!(ptr::eq(
        holder.ring(&added, "added"),
        holder.ring(&added2, "added2"),
    ));
    let _ = Members::take_ring_counts();
    let walked = walk_ids(holder.ring(&added, "added"), 0);
    let [carried, hashed, _] = Members::take_ring_counts();
    assert_eq!((carried, hashed), (0, 0));
    assert_eq!(walked.len(), 2);
    assert!(walked.contains(&ids[0]) && walked.contains(&ids[1]));
    assert!(model_gen(&holder, MODEL).has_ring());
    assert!(registry.global_generation().has_ring());
}

#[test]
fn cold_reload_shares_rings_across_same_membership_cards_and_carries_large_subsets() {
    let write_multi =
        |store: &MemoryStore, holder: &Objects<Members>, name: &str, models: &[&str]| {
            let key = format!("http://{name}:8000");
            written_ready(
                store,
                holder,
                WorkerFacts {
                    key: key.clone(),
                    engine: key,
                    incarnation: 1,
                    role: Role::Single,
                    wire_modes: WireModes::GRPC,
                    models: models.iter().map(|m| (*m).to_owned()).collect(),
                    dp_size: 1,
                    max_running: Some(4),
                    ..WorkerFacts::default()
                },
            )
        };

    let (store, holder, door) = stating();
    let g0: Vec<WorkerId> = (0..4)
        .map(|i| {
            write_multi(
                &store,
                &holder,
                &format!("g0_{i}"),
                &["a0", "a1", "a2", "a3"],
            )
        })
        .collect();
    let g1: Vec<WorkerId> = (0..4)
        .map(|i| {
            write_multi(
                &store,
                &holder,
                &format!("g1_{i}"),
                &["b0", "b1", "b2", "b3"],
            )
        })
        .collect();
    yaml(&door, POWER_OF_TWO).expect("power_of_two applies");

    let _ = Members::take_ring_counts();
    yaml(&door, CONSISTENT_HASHING).expect("consistent_hashing applies");
    let [carried, hashed, _] = Members::take_ring_counts();
    assert_eq!(
        hashed, 8,
        "cold warm hashes only the 8 fleet workers; both 4-worker groups carry from fleet and share across cards"
    );
    assert_eq!(
        carried,
        2 * 8 * 150,
        "each distinct large-subset membership scans the fleet ring once across all its cards"
    );
    let a0 = model_gen(&holder, "a0");
    let b0 = model_gen(&holder, "b0");
    let a0_ring = holder.ring(&a0, "a0");
    let b0_ring = holder.ring(&b0, "b0");
    assert!(!ptr::eq(a0_ring, b0_ring));
    for m in ["a1", "a2", "a3"] {
        assert!(ptr::eq(holder.ring(&model_gen(&holder, m), m), a0_ring));
    }
    for m in ["b1", "b2", "b3"] {
        assert!(ptr::eq(holder.ring(&model_gen(&holder, m), m), b0_ring));
    }
    let a_walk = walk_ids(a0_ring, 0);
    let b_walk = walk_ids(b0_ring, 0);
    assert!(a_walk.len() == 4 && g0.iter().all(|id| a_walk.contains(id)));
    assert!(b_walk.len() == 4 && g1.iter().all(|id| b_walk.contains(id)));

    let (small_store, small_holder, small_door) = stating();
    for i in 0..8 {
        let model = format!("s{i}");
        write_multi(&small_store, &small_holder, &format!("s{i}"), &[&model]);
    }
    for i in 0..2 {
        write_multi(
            &small_store,
            &small_holder,
            &format!("p{i}"),
            &["p0", "p1", "p2", "p3"],
        );
    }
    yaml(&small_door, POWER_OF_TWO).expect("small power_of_two");

    let _ = Members::take_ring_counts();
    yaml(&small_door, CONSISTENT_HASHING).expect("small consistent_hashing");
    let [small_carried, small_hashed, _] = Members::take_ring_counts();
    assert_eq!(
        small_carried, 0,
        "subsets smaller than 1/4 of the fleet avoid fleet point scans"
    );
    assert_eq!(
        small_hashed,
        10 + 8 + 2,
        "small multi-card group hashes its 2 workers once and shares the ring across all 4 cards"
    );
    let p0 = model_gen(&small_holder, "p0");
    let p0_ring = small_holder.ring(&p0, "p0");
    for m in ["p1", "p2", "p3"] {
        assert!(ptr::eq(
            small_holder.ring(&model_gen(&small_holder, m), m),
            p0_ring,
        ));
    }

    let (almost_store, almost_holder, almost_door) = stating();
    for i in 0..9 {
        write_multi(&almost_store, &almost_holder, &format!("k{i}"), &["almost"]);
    }
    write_multi(&almost_store, &almost_holder, "extra", &["extra"]);
    yaml(&almost_door, POWER_OF_TWO).expect("almost power_of_two");

    let _ = Members::take_ring_counts();
    yaml(&almost_door, CONSISTENT_HASHING).expect("almost consistent_hashing");
    let [almost_carried, almost_hashed, _] = Members::take_ring_counts();
    assert_eq!(
        almost_carried,
        10 * 150,
        "9-of-10 subset carries from fleet ring while 1-of-10 subset builds independently"
    );
    assert_eq!(
        almost_hashed,
        10 + 1,
        "9-of-10 subset reuses fleet points with zero extra worker hashes"
    );
}

#[test]
fn overload_switch_flip_drops_superseded_refreshed_rings_and_hashes_linearly() {
    let (store, holder, door) = stating();
    let ids = register_on(&store, &holder, "w", MODEL, 8);
    yaml(&door, CONSISTENT_HASHING).expect("consistent_hashing applies");

    let registry = holder.registry();
    let card = openai_protocol::model_card::ModelCard::new;
    for i in 0..6 {
        let object = registry
            .get_id_by_url(&format!("http://w{i}:8000"))
            .expect("registered object");
        let worker = registry.get(&object).expect("registered worker");
        assert!(registry.refresh_models(&worker, vec![card(MODEL), card("added"), card("added2")]));
    }

    let _ = Members::take_ring_counts();
    let observed = parking_lot::Mutex::new(Vec::<(usize, std::sync::Weak<_>)>::new());
    let retained_mid_flip = parking_lot::Mutex::new(Vec::new());
    let laid = holder.state_overload_switch(&store, false, &|| {
        if let Some(added) = registry.model_generation("added") {
            let added2 = model_gen(&holder, "added2");
            assert!(added.has_ring() && added2.has_ring());
            assert!(
                ptr::eq(holder.ring(&added, "added"), holder.ring(&added2, "added2")),
                "sibling refreshed models must share one ring at every intermediate size"
            );
            let len = added.members().len();
            let mut seen = observed.lock();
            for (prev_len, prev_weak) in seen.iter() {
                if *prev_len < len && prev_weak.upgrade().is_some() {
                    retained_mid_flip.lock().push((*prev_len, len));
                }
            }
            if !seen.iter().any(|(seen_len, _)| *seen_len == len) {
                seen.push((len, added.ring_weak().expect("warm ring")));
            }
        }
        true
    });
    assert_eq!(laid, 8);
    let [_, hashed, _] = Members::take_ring_counts();

    let mut sizes: Vec<usize> = observed.lock().iter().map(|(len, _)| *len).collect();
    sizes.sort_unstable();
    assert_eq!(sizes, vec![1, 2, 3, 4, 5, 6]);
    assert!(
        retained_mid_flip.lock().is_empty(),
        "superseded intermediate rings must drop before flip completes: {:?}",
        *retained_mid_flip.lock()
    );
    assert_eq!(
        hashed, 6,
        "progressive 6-worker refreshed card must hash each new worker once, not quadratically"
    );

    let added = model_gen(&holder, "added");
    let added2 = model_gen(&holder, "added2");
    assert_eq!(added.members().len(), 6);
    assert!(added.has_ring() && added2.has_ring());
    assert!(ptr::eq(
        holder.ring(&added, "added"),
        holder.ring(&added2, "added2"),
    ));
    let _ = Members::take_ring_counts();
    let walked = walk_ids(holder.ring(&added, "added"), 0);
    let [carried, final_hashed, _] = Members::take_ring_counts();
    assert_eq!((carried, final_hashed), (0, 0));
    assert_eq!(walked.len(), 6);
    for id in &ids[..6] {
        assert!(walked.contains(id));
    }
}

#[test]
fn overload_switch_flip_in_mixed_untagged_and_tagged_fleet_skips_unknown_ring() {
    let write_untagged = |store: &MemoryStore, holder: &Objects<Members>, name: &str| {
        let key = format!("http://{name}:8000");
        written_ready(
            store,
            holder,
            WorkerFacts {
                key: key.clone(),
                engine: key,
                incarnation: 1,
                role: Role::Single,
                wire_modes: WireModes::GRPC,
                models: Vec::new(),
                dp_size: 1,
                max_running: Some(4),
                ..WorkerFacts::default()
            },
        )
    };

    let (store, holder, door) = stating();
    register_on(&store, &holder, "tagged", MODEL, 4);
    for i in 0..4 {
        write_untagged(&store, &holder, &format!("untagged{i}"));
    }
    yaml(&door, CONSISTENT_HASHING).expect("consistent_hashing applies");

    let registry = holder.registry();
    let fleet_before = holder.ring(&registry.global_generation(), UNKNOWN_MODEL_ID) as *const _;
    let model_before = holder.ring(&model_gen(&holder, MODEL), MODEL) as *const _;
    let _ = Members::take_ring_counts();
    let laid = holder.state_overload_switch(&store, false, &|| true);
    assert_eq!(laid, 8);
    let [carried, hashed, _] = Members::take_ring_counts();
    assert_eq!(
        (carried, hashed),
        (0, 0),
        "mixed-fleet overload flip must not hash or build the unread unknown model-index ring"
    );
    let fleet_after = registry.global_generation();
    let model_after = model_gen(&holder, MODEL);
    assert!(fleet_after.has_ring() && model_after.has_ring());
    assert!(ptr::eq(
        holder.ring(&fleet_after, UNKNOWN_MODEL_ID),
        fleet_before
    ));
    assert!(ptr::eq(holder.ring(&model_after, MODEL), model_before));
    assert!(
        !registry
            .model_generation(UNKNOWN_MODEL_ID)
            .expect("unknown model-index entry exists")
            .has_ring(),
        "unread unknown model-index generation stays cold during mixed-fleet overload flip"
    );

    let position = holder
        .ring(&fleet_after, UNKNOWN_MODEL_ID)
        .position("unknown-mixed-key");
    let expected = walk_ids(holder.ring(&fleet_after, UNKNOWN_MODEL_ID), position)
        .first()
        .copied();
    let now = Instant::now();
    let mut buffers = FrameBuffers::default();
    let loads = Arc::new(LoadSnapshot::default());
    let own = Part::default();
    let mut frame = frame_for(UNKNOWN_MODEL_ID, 2, 1);
    let facts = frame.facts.as_mut().expect("frame has facts");
    facts.session_key = Some(proto::Identity {
        form: Some(proto::identity::Form::Plain("unknown-mixed-key".to_owned())),
    });
    facts.ring_positions = vec![position];
    let request = Checked::new(frame).expect("valid frame");
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let _ = Members::take_ring_counts();
    let decided = store
        .deciding(|world| decide(&store, world, &holder, &taken, &mut buffers, &loads, &own))
        .expect("engine decides")
        .0;
    let [wild_carried, wild_hashed, _] = Members::take_ring_counts();
    assert_eq!((wild_carried, wild_hashed), (0, 0));
    assert_eq!(
        decided.pick().and_then(|p| p.targets.first().map(|t| t.id)),
        expected,
        "unknown decision reads the warm fleet ring, not the cold unknown index entry"
    );
    assert!(
        !registry
            .model_generation(UNKNOWN_MODEL_ID)
            .expect("unknown model-index entry exists")
            .has_ring(),
        "unknown model-index entry remains cold after an unknown keyed decision"
    );

    let (all_untagged_store, all_untagged_holder, all_untagged_door) = stating();
    for i in 0..2 {
        write_untagged(&all_untagged_store, &all_untagged_holder, &format!("u{i}"));
    }
    yaml(&all_untagged_door, CONSISTENT_HASHING).expect("all-untagged consistent_hashing applies");
    let u_reg = all_untagged_holder.registry();
    let u_before =
        all_untagged_holder.ring(&u_reg.global_generation(), UNKNOWN_MODEL_ID) as *const _;
    let _ = Members::take_ring_counts();
    assert_eq!(
        all_untagged_holder.state_overload_switch(&all_untagged_store, false, &|| true),
        2
    );
    assert_eq!(Members::take_ring_counts()[..2], [0, 0]);
    let u_after = u_reg.global_generation();
    assert!(u_after.has_ring());
    assert!(ptr::eq(
        all_untagged_holder.ring(&u_after, UNKNOWN_MODEL_ID),
        u_before
    ));

    let card = openai_protocol::model_card::ModelCard::new;
    let obj = registry
        .get_id_by_url("http://untagged0:8000")
        .expect("untagged0");
    let worker = registry.get(&obj).expect("worker");
    assert!(registry.refresh_models(
        &worker,
        vec![card(UNKNOWN_MODEL_ID), card("added_after_unknown")]
    ));
    assert_eq!(holder.state_overload_switch(&store, true, &|| true), 8);
    assert!(
        model_gen(&holder, "added_after_unknown").has_ring(),
        "named model card behind an unknown primary card must still be warmed during flip"
    );
}

#[test]
fn overload_switch_flip_warms_named_ring_when_unrebuilt_member_refreshed_to_unknown() {
    let explicit = Overload {
        kv_usage_permille: Some(900),
        waiting_requests: Some(16),
    };
    let write_worker =
        |store: &MemoryStore, holder: &Objects<Members>, name: &str, overload: Overload| {
            let key = format!("http://{name}:8000");
            written_ready(
                store,
                holder,
                WorkerFacts {
                    key: key.clone(),
                    engine: key,
                    incarnation: 1,
                    role: Role::Single,
                    wire_modes: WireModes::GRPC,
                    models: vec![UNKNOWN_MODEL_ID.to_owned(), MODEL.to_owned()],
                    dp_size: 1,
                    max_running: Some(4),
                    overload,
                    ..WorkerFacts::default()
                },
            )
        };

    let (store, holder, door) = stating();
    let id_a = write_worker(&store, &holder, "a", explicit);
    let _id_b = write_worker(&store, &holder, "b", Overload::default());
    yaml(&door, CONSISTENT_HASHING).expect("consistent_hashing applies");

    let registry = holder.registry();
    let card = openai_protocol::model_card::ModelCard::new;
    for name in ["a", "b"] {
        let object = registry
            .get_id_by_url(&format!("http://{name}:8000"))
            .expect("registered object");
        let worker = registry.get(&object).expect("registered worker");
        assert!(registry.refresh_models(&worker, vec![card(UNKNOWN_MODEL_ID)]));
    }

    let laid = holder.state_overload_switch(&store, false, &|| true);
    assert_eq!(laid, 1, "only b inherits overload defaults");

    let named = model_gen(&holder, MODEL);
    assert_eq!(named.members().len(), 1);
    assert!(
        named.has_ring(),
        "named model generation remaining after b drops m must be warmed before publication"
    );
    let _ = Members::take_ring_counts();
    let walked = walk_ids(holder.ring(&named, MODEL), 0);
    let [carried, hashed, _] = Members::take_ring_counts();
    assert_eq!((carried, hashed), (0, 0));
    assert_eq!(walked, vec![id_a]);
}

#[test]
fn overload_switch_flip_deduplicates_alternating_dropped_card_pools() {
    let explicit = Overload {
        kv_usage_permille: Some(900),
        waiting_requests: Some(16),
    };
    let write_pool = |store: &MemoryStore,
                      holder: &Objects<Members>,
                      name: &str,
                      models: Vec<String>,
                      overload: Overload| {
        let key = format!("http://{name}:8000");
        written_ready(
            store,
            holder,
            WorkerFacts {
                key: key.clone(),
                engine: key,
                incarnation: 1,
                role: Role::Single,
                wire_modes: WireModes::GRPC,
                models,
                dp_size: 1,
                max_running: Some(4),
                overload,
                ..WorkerFacts::default()
            },
        )
    };

    let a_models: Vec<String> = (0..16).map(|i| format!("pool_a_{i}")).collect();
    let b_models: Vec<String> = (0..16).map(|i| format!("pool_b_{i}")).collect();
    let mut shared_models = vec!["keep".to_owned()];
    shared_models.extend(a_models.iter().cloned());
    shared_models.extend(b_models.iter().cloned());

    let (store, holder, door) = stating();
    for i in 0..3 {
        write_pool(
            &store,
            &holder,
            &format!("pa{i}"),
            a_models.clone(),
            explicit,
        );
        write_pool(
            &store,
            &holder,
            &format!("pb{i}"),
            b_models.clone(),
            explicit,
        );
    }
    write_pool(
        &store,
        &holder,
        "shared",
        shared_models,
        Overload::default(),
    );
    yaml(&door, CONSISTENT_HASHING).expect("consistent_hashing applies");

    let registry = holder.registry();
    let shared_obj = registry
        .get_id_by_url("http://shared:8000")
        .expect("shared object");
    let shared_worker = registry.get(&shared_obj).expect("shared worker");
    let card = openai_protocol::model_card::ModelCard::new;
    assert!(registry.refresh_models(&shared_worker, vec![card("keep")]));
    holder.warm_rings();

    let _ = Members::take_ring_counts();
    let laid = holder.state_overload_switch(&store, false, &|| true);
    assert_eq!(laid, 1, "only shared inherits overload defaults");
    let [carried, hashed, _] = Members::take_ring_counts();

    let a0 = model_gen(&holder, &a_models[0]);
    let b0 = model_gen(&holder, &b_models[0]);
    assert!(a0.has_ring() && b0.has_ring());
    assert_eq!(a0.members().len(), 3);
    assert_eq!(b0.members().len(), 3);
    let a0_ring = holder.ring(&a0, &a_models[0]);
    let b0_ring = holder.ring(&b0, &b_models[0]);
    assert!(!ptr::eq(a0_ring, b0_ring));
    for m in &a_models[1..] {
        let g = model_gen(&holder, m);
        assert!(g.has_ring());
        assert!(
            ptr::eq(holder.ring(&g, m), a0_ring),
            "all remaining pool_a cards must share one staged ring, not rebuild on alternation"
        );
    }
    for m in &b_models[1..] {
        let g = model_gen(&holder, m);
        assert!(g.has_ring());
        assert!(
            ptr::eq(holder.ring(&g, m), b0_ring),
            "all remaining pool_b cards must share one staged ring, not rebuild on alternation"
        );
    }
    assert_eq!(
        hashed, 0,
        "remaining pools must carry from their pre-flip rings with zero hashes across all 32 dropped cards"
    );
    assert_eq!(
        carried,
        2 * 4 * 150,
        "each distinct remaining pool scans its 4-worker pre-flip ring once across all 32 dropped cards"
    );
}

#[test]
fn overload_switch_flip_refreshed_from_model_to_explicit_unknown_hashes_linearly() {
    let (store, holder, door) = stating();
    register_on(&store, &holder, "w", MODEL, 6);
    yaml(&door, CONSISTENT_HASHING).expect("consistent_hashing applies");

    let registry = holder.registry();
    let fleet_before = holder.ring(&registry.global_generation(), UNKNOWN_MODEL_ID) as *const _;
    let card = openai_protocol::model_card::ModelCard::new;
    for i in 0..6 {
        let object = registry
            .get_id_by_url(&format!("http://w{i}:8000"))
            .expect("registered object");
        let worker = registry.get(&object).expect("registered worker");
        assert!(registry.refresh_models(&worker, vec![card(UNKNOWN_MODEL_ID)]));
    }

    let _ = Members::take_ring_counts();
    let seen_m = parking_lot::Mutex::new(Vec::<(usize, std::sync::Weak<_>)>::new());
    let retained_m = parking_lot::Mutex::new(Vec::new());
    let seen_u = parking_lot::Mutex::new(Vec::<usize>::new());
    let warm_u = parking_lot::Mutex::new(Vec::<usize>::new());
    let laid = holder.state_overload_switch(&store, false, &|| {
        if let Some(m) = registry.model_generation(MODEL) {
            assert!(m.has_ring(), "shrinking named model ring stays warm");
            let len = m.members().len();
            let mut seen = seen_m.lock();
            for (prev_len, prev_weak) in seen.iter() {
                if *prev_len > len && prev_weak.upgrade().is_some() {
                    retained_m.lock().push((*prev_len, len));
                }
            }
            if !seen.iter().any(|(seen_len, _)| *seen_len == len) {
                seen.push((len, m.ring_weak().expect("warm m ring")));
            }
        }
        if let Some(u) = registry.model_generation(UNKNOWN_MODEL_ID) {
            let len = u.members().len();
            let mut seen = seen_u.lock();
            if !seen.contains(&len) {
                seen.push(len);
            }
            if u.has_ring() {
                warm_u.lock().push(len);
            }
        }
        true
    });
    assert_eq!(laid, 6);
    let [_, hashed, _] = Members::take_ring_counts();

    assert_eq!(
        hashed, 0,
        "refreshing 6 workers from m to explicit [\"unknown\"] must carry from pre-flip ring with zero hashes"
    );
    assert!(
        warm_u.lock().is_empty(),
        "unread unknown model-index ring must never be built during flip: {:?}",
        *warm_u.lock()
    );
    assert!(
        retained_m.lock().is_empty(),
        "superseded intermediate m rings must drop mid-flip: {:?}",
        *retained_m.lock()
    );
    let mut m_sizes: Vec<usize> = seen_m.lock().iter().map(|(len, _)| *len).collect();
    m_sizes.sort_unstable();
    assert_eq!(m_sizes, vec![1, 2, 3, 4, 5]);
    let mut u_sizes = seen_u.lock().clone();
    u_sizes.sort_unstable();
    assert_eq!(u_sizes, vec![1, 2, 3, 4, 5, 6]);
    assert!(registry.model_generation(MODEL).is_none());
    assert!(
        !registry
            .model_generation(UNKNOWN_MODEL_ID)
            .expect("unknown model-index entry exists")
            .has_ring(),
        "final unknown model-index generation stays cold"
    );
    let fleet_after = registry.global_generation();
    assert!(fleet_after.has_ring());
    assert!(ptr::eq(
        holder.ring(&fleet_after, UNKNOWN_MODEL_ID),
        fleet_before
    ));
}

#[test]
fn overload_switch_flip_refreshed_between_named_models_hashes_linearly() {
    let (store, holder, door) = stating();
    register_on(&store, &holder, "w", MODEL, 6);
    yaml(&door, CONSISTENT_HASHING).expect("consistent_hashing applies");

    let registry = holder.registry();
    let fleet_before = holder.ring(&registry.global_generation(), UNKNOWN_MODEL_ID) as *const _;
    let card = openai_protocol::model_card::ModelCard::new;
    for i in 0..6 {
        let object = registry
            .get_id_by_url(&format!("http://w{i}:8000"))
            .expect("registered object");
        let worker = registry.get(&object).expect("registered worker");
        assert!(registry.refresh_models(&worker, vec![card(SECOND_MODEL)]));
    }

    let _ = Members::take_ring_counts();
    let seen_m = parking_lot::Mutex::new(Vec::<usize>::new());
    let seen_m2 = parking_lot::Mutex::new(Vec::<usize>::new());
    let laid = holder.state_overload_switch(&store, false, &|| {
        if let Some(m) = registry.model_generation(MODEL) {
            assert!(m.has_ring());
            let len = m.members().len();
            let mut seen = seen_m.lock();
            if !seen.contains(&len) {
                seen.push(len);
            }
        }
        if let Some(m2) = registry.model_generation(SECOND_MODEL) {
            assert!(m2.has_ring());
            let len = m2.members().len();
            let mut seen = seen_m2.lock();
            if !seen.contains(&len) {
                seen.push(len);
            }
        }
        true
    });
    assert_eq!(laid, 6);
    let [_, hashed, _] = Members::take_ring_counts();

    assert_eq!(
        hashed, 5,
        "refreshing 6 workers from m to m2 must carry shrinking m with zero hashes and hash only growing m2 (5; size 6 reuses fleet)"
    );
    let mut m_sizes = seen_m.lock().clone();
    m_sizes.sort_unstable();
    assert_eq!(m_sizes, vec![1, 2, 3, 4, 5]);
    let mut m2_sizes = seen_m2.lock().clone();
    m2_sizes.sort_unstable();
    assert_eq!(m2_sizes, vec![1, 2, 3, 4, 5, 6]);
    assert!(registry.model_generation(MODEL).is_none());
    let final_m2 = model_gen(&holder, SECOND_MODEL);
    assert_eq!(final_m2.members().len(), 6);
    assert!(final_m2.has_ring());
    assert!(ptr::eq(holder.ring(&final_m2, SECOND_MODEL), fleet_before));
}

#[test]
fn overload_switch_flip_overlapping_multi_model_drops_hash_zero_workers() {
    let explicit = Overload {
        kv_usage_permille: Some(900),
        waiting_requests: Some(16),
    };
    let write_worker = |store: &MemoryStore,
                        holder: &Objects<Members>,
                        name: &str,
                        models: Vec<String>,
                        overload: Overload| {
        let key = format!("http://{name}:8000");
        written_ready(
            store,
            holder,
            WorkerFacts {
                key: key.clone(),
                engine: key,
                incarnation: 1,
                role: Role::Single,
                wire_modes: WireModes::GRPC,
                models,
                dp_size: 1,
                max_running: Some(4),
                overload,
                ..WorkerFacts::default()
            },
        )
    };

    let cards: Vec<String> = (0..100).map(|i| format!("ov_{i}")).collect();
    let mut shared_models = vec!["keep".to_owned()];
    shared_models.extend(cards.iter().cloned());

    let (store, holder, door) = stating();
    let common: Vec<WorkerId> = (0..4)
        .map(|i| write_worker(&store, &holder, &format!("c{i}"), cards.clone(), explicit))
        .collect();
    let unique: Vec<WorkerId> = cards
        .iter()
        .enumerate()
        .map(|(i, m)| write_worker(&store, &holder, &format!("u{i}"), vec![m.clone()], explicit))
        .collect();
    write_worker(
        &store,
        &holder,
        "shared",
        shared_models,
        Overload::default(),
    );
    yaml(&door, CONSISTENT_HASHING).expect("consistent_hashing applies");

    let registry = holder.registry();
    let shared_obj = registry
        .get_id_by_url("http://shared:8000")
        .expect("shared object");
    let shared_worker = registry.get(&shared_obj).expect("shared worker");
    let card = openai_protocol::model_card::ModelCard::new;
    assert!(registry.refresh_models(&shared_worker, vec![card("keep")]));
    holder.warm_rings();

    let _ = Members::take_ring_counts();
    let laid = holder.state_overload_switch(&store, false, &|| true);
    assert_eq!(laid, 1, "only shared inherits overload defaults");
    let [carried, hashed, _] = Members::take_ring_counts();
    assert_eq!(
        hashed, 0,
        "dropping 100 overlapping distinct model pools must carry every model from its pre-flip ring with zero hashes"
    );
    assert_eq!(
        carried,
        100 * 6 * 150,
        "each of the 100 distinct overlapping pools carries from its 6-worker pre-flip ring once"
    );

    for m in &cards {
        let g = model_gen(&holder, m);
        assert_eq!(g.members().len(), 5);
        assert!(g.has_ring(), "shrunk overlapping model {m} must stay warm");
    }
    let g0 = model_gen(&holder, &cards[0]);
    let g1 = model_gen(&holder, &cards[1]);
    assert!(!ptr::eq(
        holder.ring(&g0, &cards[0]),
        holder.ring(&g1, &cards[1]),
    ));
    for &idx in &[0_usize, 99] {
        let g = model_gen(&holder, &cards[idx]);
        let walked = walk_ids(holder.ring(&g, &cards[idx]), 0);
        assert_eq!(walked.len(), 5);
        for id in &common {
            assert!(walked.contains(id));
        }
        assert!(walked.contains(&unique[idx]));
    }
    assert_eq!(Members::take_ring_counts()[..2], [0, 0]);
}
