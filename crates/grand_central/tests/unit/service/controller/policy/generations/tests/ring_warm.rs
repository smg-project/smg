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
    document::operator::test_support::stock,
    engine::view::{Role, WireModes, WorkerId},
    policies::consistent_hashing::LentRing,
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
    store::{memory::seam, MemoryStore},
    worker_host::{Members, Objects},
};

const MODEL: &str = "m";
const SECOND_MODEL: &str = "m2";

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

fn on_outside_warm(hook: impl FnOnce() + 'static) {
    OUTSIDE_WARM.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

fn stating() -> (Arc<MemoryStore>, Arc<Objects<Members>>, Generations) {
    let store = Arc::new(MemoryStore::new());
    let holder =
        Arc::new(Objects::new(Arc::new(WorkerRegistry::new())).with_overload_thresholds(START));
    let lag = Lag::new(Duration::ZERO).1;
    let door = Generations::stating(Arc::clone(&store), stock(), Arc::clone(&holder), None, lag);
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
    assert!(model_gen(&holder, MODEL).has_ring());
    assert!(model_gen(&holder, SECOND_MODEL).has_ring());
    assert!(holder.registry().global_generation().has_ring());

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
        let mut seen = seen_fleet.lock();
        if !seen.iter().any(|prev| Arc::ptr_eq(prev, &fleet)) {
            seen.push(fleet);
        }
        true
    });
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
