use std::{
    future::{poll_fn, Future},
    pin::pin,
    sync::Arc,
    task::Poll,
    time::{Duration, Instant},
};

use smg_worker::{
    identity::basic::Worker,
    registry::{event::WorkerEvent, WorkerId as ObjectId},
};
use tokio::sync::broadcast::Receiver;

use crate::{
    document::{AppliedSpec, PolicySpec},
    engine::{
        decision::Targets,
        decision_engine::{DecisionRefused, Request, RequestMaker},
        framework::{Picker, TieBand},
        in_process::{LendsLists, Loaded, WorkerLists},
        view::{Candidate, RequestFacts},
        InProcess, Members,
    },
    stages::{registry::StageRegistry, Lifecycle},
    store::{MemoryStore, WorkerFacts},
    tracking::lease::Membership,
};

struct Unmade;

impl RequestMaker for Unmade {
    fn model(&self) -> &str {
        "model-a"
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        panic!("the case's own panic, inside a decision")
    }
}

impl LendsLists for Unmade {
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::None
    }
}

#[derive(Debug)]
struct Deaf;

impl Lifecycle for Deaf {
    fn on_membership(&self, change: &Membership<'_>) {
        assert!(
            !matches!(change, Membership::Added(_)),
            "the case's own panic, at a word of membership"
        );
    }
}

impl Picker for Deaf {
    fn name(&self) -> &'static str {
        "deaf"
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        _: &[Candidate],
        _: &[u32],
        _: &[f32],
        _: TieBand,
        _: &mut Targets,
    ) {
    }
}

struct Unread;

impl Members for Unread {
    fn events(&self) -> Receiver<WorkerEvent> {
        panic!("the case's own panic, in a step of the engine's task")
    }

    fn standing(&self) -> Vec<(ObjectId, Arc<dyn Worker>)> {
        Vec::new()
    }
}

fn member(key: &str) -> WorkerFacts {
    WorkerFacts {
        key: key.to_owned(),
        engine: key.to_owned(),
        incarnation: 1,
        models: vec!["model-a".to_owned()],
        dp_size: 1,
        max_running: Some(4),
        ..WorkerFacts::default()
    }
}

fn decision(front: Loaded<'_, '_>) {
    let refused = front.decide_without_lease(&Unmade, Instant::now());
    assert_eq!(refused.err(), Some(DecisionRefused::Faulted));
}

async fn step(engine: &InProcess) {
    engine.set_registry(Arc::new(Unread));
    let mut task = pin!(engine.run());
    let goes_on = poll_fn(|cx| Poll::Ready(task.as_mut().poll(cx).is_pending()));
    assert!(goes_on.await, "the task waits for its next tick");
}

#[tokio::test(start_paused = true)]
async fn the_panics_a_stores_engine_held_are_counted_past_their_documents() {
    let store = MemoryStore::new();
    let mut stages = StageRegistry::builtin();
    let added = stages.picker("deaf", || -> Box<dyn Picker> { Box::new(Deaf) });
    added.expect("a free name");
    let apply = |number| {
        let mut document = PolicySpec::preset("random").expect("a preset of this build");
        document.generation = number;
        for profile in document.profiles.values_mut() {
            profile.pick = "deaf".into();
        }
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        let spec = spec.expect("the stages hold the picker");
        store.apply(spec).expect("above the standing one");
    };
    let held = || {
        let held = store.stats().engine_faults;
        [held.decisions, held.events, held.upkeep]
    };
    assert_eq!(held(), [0, 0, 0]);
    store.deciding(|world| decision(world.front()));
    assert_eq!(held(), [1, 0, 0]);
    apply(1);
    assert_eq!(held(), [1, 0, 0], "a document starts no count again");

    let first = store.snapshot();
    let engine = &first.applied().engine;
    decision(first.front());
    store.upsert(member("http://worker-a:8000"));
    step(engine).await;
    assert_eq!(held(), [2, 1, 1]);
    apply(2);
    assert_eq!(held(), [2, 1, 1], "behind an apply");
    store.deciding(|world| decision(world.front()));
    store.upsert(member("http://worker-b:8000"));
    assert_eq!(held(), [3, 2, 1]);

    apply(3);
    assert_eq!(held(), [3, 2, 1], "behind the hand-back");
    decision(first.front());
    step(engine).await;
    step(engine).await;
    assert_eq!(held(), [4, 2, 3]);
    drop(first);
    assert_eq!(held(), [4, 2, 3], "behind the reader's world");
}

/// A separate engine clock could make a recent lease timestamp look like a future send.
#[test]
fn a_stores_engine_reads_the_stores_clock() {
    let store = MemoryStore::new();
    let at = Instant::now() + Duration::from_secs(5);
    let engines = |store: &MemoryStore| store.deciding(|world| world.front().clock().micros(at));
    for number in 1..=3 {
        let mut document = PolicySpec::preset("round_robin").expect("a preset of this build");
        document.generation = number;
        let spec = AppliedSpec::validate(&document).expect("a preset validates");
        store.apply(spec).expect("above the standing one");
        assert_eq!(
            engines(&store),
            store.micros(at),
            "under generation {number}"
        );
    }
}

#[cfg(feature = "controller")]
#[test]
fn copies_world_follows_shadow_generations_and_keeps_isolated_indexes() {
    use crate::engine::{CacheIndex, CacheIndexes};

    struct TaggedIndexes(u32);

    impl CacheIndexes for TaggedIndexes {
        fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
            None
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            Some(self.0)
        }
    }

    let catalog = StageRegistry::builtin()
        .holding_labels()
        .sending_copies()
        .stating_places_by_frames();
    let shadow_doc = |generation: u64, trial_label: &str| {
        let yaml = format!(
            "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane={trial_label}]
profiles:
  current: {{ pick: round-robin }}
bindings:
  - match: {{ model: \"*\" }}
    labels: [lane=live]
    profile: current
    shadow: {{ labels: [lane={trial_label}], percent: 100 }}
"
        );
        let mut doc: PolicySpec = serde_yaml::from_str(&yaml).expect("shadow spec");
        doc.generation = generation;
        AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid shadow spec")
    };
    let plain_doc = |generation: u64| {
        let mut doc = PolicySpec::preset("round_robin").expect("preset");
        doc.generation = generation;
        AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid plain spec")
    };

    let store = MemoryStore::new();
    store.lend_cache_indexes(Arc::new(TaggedIndexes(16)));
    store.lend_copy_cache_indexes(Arc::new(TaggedIndexes(32)));

    // Gen 1 with shadow: copies_world exists at gen 1 with its own engine and copy indexes.
    store.apply(shadow_doc(1, "trial")).expect("apply gen 1");
    let gen1_digest = store.deciding(|world| {
        let copies = world.copies_world().expect("copies world stands");
        assert_eq!(copies.spec().generation(), 1);
        assert_eq!(world.front().affinity().block_size("m"), Some(16));
        assert_eq!(copies.front().affinity().block_size("m"), Some(32));
        copies.spec().digest()
    });

    // Gen 2 in-place shadow update (`Some`/`Some` arm): copies_world adopts the new copy policy
    // and keeps its isolated copy indexes.
    store.apply(shadow_doc(2, "canary")).expect("apply gen 2");
    let gen2 = store.snapshot();
    let gen2_copies = gen2.copies_world().expect("copies world updated");
    assert_eq!(gen2_copies.spec().generation(), 2);
    assert_ne!(
        gen2_copies.spec().digest(),
        gen1_digest,
        "in-place shadow update must replace the copies policy"
    );
    assert_eq!(gen2.front().affinity().block_size("m"), Some(16));
    assert_eq!(gen2_copies.front().affinity().block_size("m"), Some(32));
    assert!(
        gen2_copies.front().still_in_force(),
        "gen 2 copies front must be in force before shadow removal"
    );

    // Gen 3 without shadow: copies_world retires to None.
    store.apply(plain_doc(3)).expect("apply gen 3");
    assert!(store.deciding(|world| world.copies_world().is_none()));
    assert!(
        !gen2_copies.front().still_in_force(),
        "removing shadow must retire a non-keeper copies engine"
    );

    // Gen 4 re-adding shadow: fresh copies_world gets copy_indexes re-attached.
    store.apply(shadow_doc(4, "trial")).expect("apply gen 4");
    store.deciding(|world| {
        let copies = world.copies_world().expect("copies world returns");
        assert_eq!(copies.spec().generation(), 4);
        assert!(copies.front().still_in_force());
        assert_eq!(world.front().affinity().block_size("m"), Some(16));
        assert_eq!(copies.front().affinity().block_size("m"), Some(32));
    });
    assert!(
        !gen2_copies.front().still_in_force(),
        "re-adding shadow must leave the retired gen 2 copies front out of force"
    );
}

#[cfg(feature = "controller")]
#[test]
fn copies_faults_do_not_enter_or_lower_live_store_fault_totals() {
    use crate::{
        document::spec::Needs,
        engine::{
            framework::{Scorer, TieBand},
            in_process::RevisionChange,
            view::{Candidate, RequestFacts, WorkerId},
        },
        stages::Lifecycle,
        tracking::lease::{EventSet, Membership},
    };

    #[derive(Debug)]
    struct PanicOnShadowAdd;

    impl Lifecycle for PanicOnShadowAdd {
        fn hears(&self) -> EventSet {
            EventSet::ALL
        }

        fn on_membership(&self, change: &Membership<'_>) {
            if matches!(change, Membership::Added(_)) {
                panic!("intentional copies membership fault");
            }
        }
    }

    impl Scorer for PanicOnShadowAdd {
        fn name(&self) -> &'static str {
            "panic-on-add"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }

        fn needs(&self) -> Needs {
            Needs::default()
        }
    }

    let mut catalog = StageRegistry::builtin()
        .holding_labels()
        .sending_copies()
        .stating_places_by_frames();
    catalog
        .scorer("panic-on-add", || Box::new(PanicOnShadowAdd))
        .expect("free scorer name");

    let shadow_doc = |generation: u64| {
        let mut doc: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  faulty:
    score: [panic-on-add]
    pick: best
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: faulty
    shadow: { labels: [lane=trial], percent: 100 }
",
        )
        .expect("shadow spec");
        doc.generation = generation;
        AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid shadow spec")
    };
    let plain_doc = |generation: u64| {
        let mut doc = PolicySpec::preset("round_robin").expect("preset");
        doc.generation = generation;
        AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid plain spec")
    };

    let store = MemoryStore::new();
    store.apply(shadow_doc(1)).expect("apply shadow gen 1");
    store.deciding(|world| {
        world
            .copies_world()
            .expect("copies world stands")
            .applied()
            .on_membership_revised(
                &Membership::Added(WorkerId(1)),
                RevisionChange::Set(WorkerId(1), 1),
            );
    });

    // Copies engine recorded an event fault internally, but live store fault totals must not
    // include copies counts (otherwise removing shadow lowers the absolute counter).
    let copies_events = store.deciding(|world| {
        world
            .copies_world()
            .expect("copies world stands")
            .applied()
            .faults()
            .events
    });
    assert_eq!(copies_events, 1, "copies engine should have faulted once");
    assert_eq!(
        store.stats().engine_faults.events,
        0,
        "copies-only fault must stay off live store totals"
    );

    // A store-level membership addition forwards to both engines: copies increments to 2 while the
    // store exports only the 1 live fault, and that live count survives shadow removal unchanged.
    store.upsert(member("http://worker-a:8000"));
    let copies_events_after = store.deciding(|world| {
        world
            .copies_world()
            .expect("copies world stands")
            .applied()
            .faults()
            .events
    });
    assert_eq!(copies_events_after, 2, "membership forwarded to copies too");
    let during = store.stats().engine_faults;
    assert_eq!(during.events, 1, "store totals count live event fault once");

    store.apply(plain_doc(2)).expect("remove shadow gen 2");
    let after = store.stats().engine_faults;
    assert_eq!(after.events, 1, "live fault count must not reset or drop");
    assert!(after.decisions >= during.decisions);
    assert!(after.upkeep >= during.upkeep);
}

#[cfg(feature = "controller")]
#[tokio::test(start_paused = true)]
async fn copies_faults_survive_shadow_reloads_removals_and_retained_worlds_without_moving_live() {
    use crate::engine::{in_process::RevisionChange, view::WorkerId};

    let mut catalog = StageRegistry::builtin()
        .holding_labels()
        .sending_copies()
        .stating_places_by_frames();
    catalog
        .picker("deaf", || -> Box<dyn Picker> { Box::new(Deaf) })
        .expect("free picker name");

    let shadow_doc = |generation: u64, trial_label: &str| {
        let yaml = format!(
            "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane={trial_label}]
profiles:
  faulty: {{ pick: deaf }}
bindings:
  - match: {{ model: \"*\" }}
    labels: [lane=live]
    profile: faulty
    shadow: {{ labels: [lane={trial_label}], percent: 100 }}
"
        );
        let mut doc: PolicySpec = serde_yaml::from_str(&yaml).expect("shadow spec");
        doc.generation = generation;
        AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid shadow spec")
    };
    let plain_doc = |generation: u64| {
        let mut doc = PolicySpec::preset("round_robin").expect("preset");
        doc.generation = generation;
        AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid plain spec")
    };
    let live = |store: &MemoryStore| {
        let held = store.stats().engine_faults;
        [held.decisions, held.events, held.upkeep]
    };
    let copies = |store: &MemoryStore| {
        let held = store.copies_faults();
        [held.decisions, held.events, held.upkeep]
    };
    let copies_from_world = |store: &MemoryStore| {
        store.deciding(|world| {
            let held = world
                .copies_world()
                .expect("copies world stands")
                .applied()
                .faults();
            [held.decisions, held.events, held.upkeep]
        })
    };

    let store = MemoryStore::new();
    assert_eq!(live(&store), [0, 0, 0]);
    assert_eq!(copies(&store), [0, 0, 0]);
    store.apply(shadow_doc(1, "trial")).expect("apply gen 1");
    assert_eq!(live(&store), [0, 0, 0]);
    assert_eq!(copies(&store), [0, 0, 0]);
    assert_eq!(copies_from_world(&store), [0, 0, 0]);

    let gen1 = store.snapshot();
    let gen1_copies = gen1.copies_world().expect("gen 1 copies");
    decision(gen1_copies.front());
    gen1_copies.applied().on_membership_revised(
        &Membership::Added(WorkerId(1)),
        RevisionChange::Set(WorkerId(1), 1),
    );
    step(&gen1_copies.applied().engine).await;
    drop(gen1);
    assert_eq!(copies(&store), [1, 1, 1]);
    assert_eq!(copies_from_world(&store), [1, 1, 1]);
    assert_eq!(live(&store), [0, 0, 0], "live stays untouched");

    store.apply(shadow_doc(2, "canary")).expect("apply gen 2");
    assert_eq!(copies(&store), [1, 1, 1]);
    assert_eq!(
        copies_from_world(&store),
        [1, 1, 1],
        "in-place shadow update preserves copies faults"
    );
    let retained = store.snapshot();
    store.upsert(member("http://worker-a:8000"));
    assert_eq!(copies(&store), [1, 2, 1]);
    assert_eq!(copies_from_world(&store), [1, 2, 1]);
    assert_eq!(live(&store), [0, 1, 0]);

    store.apply(plain_doc(3)).expect("remove shadow gen 3");
    assert!(store.deciding(|world| world.copies_world().is_none()));
    assert_eq!(copies(&store), [1, 2, 1], "copies faults survive removal");
    assert_eq!(live(&store), [0, 1, 0], "live does not drop");

    let retained_copies = retained.copies_world().expect("retained gen 2 copies");
    decision(retained_copies.front());
    step(&retained_copies.applied().engine).await;
    assert_eq!(
        copies(&store),
        [2, 2, 2],
        "retained copies faults still count while shadow is absent"
    );
    drop(retained);
    assert_eq!(copies(&store), [2, 2, 2]);
    assert_eq!(
        live(&store),
        [0, 1, 0],
        "retained copies faults stay off live"
    );

    store
        .apply(shadow_doc(4, "trial"))
        .expect("re-add shadow gen 4");
    assert_eq!(copies(&store), [2, 2, 2]);
    assert_eq!(
        copies_from_world(&store),
        [2, 2, 2],
        "re-added copies engine must continue from store-lifetime counts"
    );
    let gen4 = store.snapshot();
    let gen4_copies = gen4.copies_world().expect("gen 4 copies");
    decision(gen4_copies.front());
    step(&gen4_copies.applied().engine).await;
    decision(gen4.front());
    drop(gen4);
    assert_eq!(copies(&store), [3, 2, 3]);
    assert_eq!(copies_from_world(&store), [3, 2, 3]);
    assert_eq!(live(&store), [1, 1, 0]);

    store.apply(plain_doc(5)).expect("remove shadow gen 5");
    assert_eq!(copies(&store), [3, 2, 3]);
    assert_eq!(live(&store), [1, 1, 0]);
}

#[cfg(feature = "controller")]
impl super::Applied {
    pub(crate) fn keeper_revisions(&self) -> (usize, usize) {
        self.engine.keeper_revisions()
    }
}

#[cfg(feature = "controller")]
mod shadow_plugin_membership {
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    };

    use crate::{
        document::{AppliedSpec, Needs, PolicySpec},
        engine::{
            decision::{shed, Decision, ShedReason, Target},
            framework::{DecisionScope, Scorer, Scratch, TieBand},
            view::{Candidate, Constraints, PoolFacts, RequestFacts, Role, WorkerId},
            InProcess,
        },
        plugins::shared::{BoundPlugin, Failure, Fallback, Loaded},
        stages::{registry::StageRegistry, Forwarding, Lifecycle},
        store::{MemoryStore, WorkerFacts},
        tracking::lease::{
            EventKind, EventSet, Lease, Membership, Outcome, ReleaseReason, Side, Signal,
        },
    };

    #[derive(Debug)]
    struct SharedPlugin {
        name: &'static str,
        observes: EventSet,
        snapshots: AtomicUsize,
        added: AtomicUsize,
        removed: AtomicUsize,
        issued: AtomicUsize,
    }

    impl SharedPlugin {
        fn new(name: &'static str, observes: EventSet) -> Arc<Self> {
            Arc::new(Self {
                name,
                observes,
                snapshots: AtomicUsize::new(0),
                added: AtomicUsize::new(0),
                removed: AtomicUsize::new(0),
                issued: AtomicUsize::new(0),
            })
        }

        fn counts(&self) -> (usize, usize, usize) {
            (
                self.snapshots.load(Ordering::Relaxed),
                self.added.load(Ordering::Relaxed),
                self.removed.load(Ordering::Relaxed),
            )
        }
    }

    #[derive(Debug)]
    struct PerBuildBound {
        plugin: Arc<SharedPlugin>,
        observer_taken: Arc<AtomicBool>,
    }

    impl DecisionScope for PerBuildBound {
        fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}
        fn close(&self) {}
    }

    impl BoundPlugin for PerBuildBound {
        fn name(&self) -> &'static str {
            self.plugin.name
        }

        fn failure(&self) -> Failure {
            Failure::Open
        }

        fn needs(&self) -> Needs {
            Needs::default()
        }

        fn observes(&self) -> EventSet {
            self.plugin.observes
        }

        fn plugin_id(&self) -> usize {
            Arc::as_ptr(&self.plugin) as usize
        }

        fn take_observer(&self) -> bool {
            !self.observer_taken.swap(true, Ordering::Relaxed)
        }

        fn retain(&self, _: &RequestFacts<'_>, _: &mut Vec<u32>) -> Result<(), Fallback> {
            Ok(())
        }

        fn keep(&self, _: &RequestFacts<'_>, _: u32) -> Result<bool, Fallback> {
            Ok(true)
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[u32],
            out: &mut [f32],
        ) -> Result<TieBand, Fallback> {
            out.fill(0.5);
            Ok(TieBand::NORMALIZED)
        }

        fn pick(&self, _: &RequestFacts<'_>, kept: &[u32], _: &[f32]) -> Result<u32, Fallback> {
            kept.first().copied().ok_or(Fallback)
        }

        fn observe_issued(&self, _: &Lease, _: &Decision) {
            self.plugin.issued.fetch_add(1, Ordering::Relaxed);
        }

        fn observe_dispatched(&self, _: &Lease, _: &Target, _: Side, _: u32) {}

        fn observe_completed(&self, _: &Lease, _: &Outcome) {}

        fn observe_released(&self, _: &Lease, _: ReleaseReason) {}

        fn observe_membership(&self, change: &Membership<'_>) {
            match change {
                Membership::Snapshot(_) => {
                    self.plugin.snapshots.fetch_add(1, Ordering::Relaxed);
                }
                Membership::Added(_) => {
                    self.plugin.added.fetch_add(1, Ordering::Relaxed);
                }
                Membership::Removed(_) => {
                    self.plugin.removed.fetch_add(1, Ordering::Relaxed);
                }
                _ => {}
            }
        }

        fn observe_signal(&self, _: &Signal<'_>) {}
    }

    impl Loaded for SharedPlugin {
        type Bound = PerBuildBound;

        fn name(&self) -> &'static str {
            self.name
        }

        fn observes(&self) -> EventSet {
            self.observes
        }

        fn hold(self: &Arc<Self>) -> Box<dyn Fn() -> Arc<PerBuildBound>> {
            let plugin = Arc::clone(self);
            let observer_taken = Arc::new(AtomicBool::new(false));
            Box::new(move || {
                Arc::new(PerBuildBound {
                    plugin: Arc::clone(&plugin),
                    observer_taken: Arc::clone(&observer_taken),
                })
            })
        }
    }

    #[derive(Debug)]
    struct ProbeScorer {
        snapshots: Arc<AtomicUsize>,
        added: Arc<AtomicUsize>,
        removed: Arc<AtomicUsize>,
    }

    impl Lifecycle for ProbeScorer {
        fn hears(&self) -> EventSet {
            EventSet::of([EventKind::Membership])
        }

        fn on_membership(&self, change: &Membership<'_>) {
            match change {
                Membership::Snapshot(_) => {
                    self.snapshots.fetch_add(1, Ordering::Relaxed);
                }
                Membership::Added(_) => {
                    self.added.fetch_add(1, Ordering::Relaxed);
                }
                Membership::Removed(_) => {
                    self.removed.fetch_add(1, Ordering::Relaxed);
                }
                _ => {}
            }
        }
    }

    impl Scorer for ProbeScorer {
        fn name(&self) -> &'static str {
            "probe-scorer"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }

        fn needs(&self) -> Needs {
            Needs::default()
        }
    }

    fn worker(key: &str) -> WorkerFacts {
        WorkerFacts {
            key: key.to_owned(),
            engine: key.to_owned(),
            incarnation: 1,
            models: vec!["model-a".to_owned()],
            dp_size: 1,
            max_running: Some(4),
            ..WorkerFacts::default()
        }
    }

    fn controller_catalog() -> StageRegistry {
        StageRegistry::builtin()
            .holding_labels()
            .sending_copies()
            .stating_places_by_frames()
    }

    fn parse_spec(yaml: &str, generation: u64, catalog: &StageRegistry) -> AppliedSpec {
        let mut doc: PolicySpec = serde_yaml::from_str(yaml).expect("valid policy yaml");
        doc.generation = generation;
        AppliedSpec::validate_in(&doc, catalog, &[]).expect("valid policy spec")
    }

    #[test]
    fn shared_live_and_shadow_plugin_receives_each_membership_event_once_in_controller() {
        let plugin = SharedPlugin::new("shared-p", EventSet::of([EventKind::Membership]));
        let probe_snaps = Arc::new(AtomicUsize::new(0));
        let probe_added = Arc::new(AtomicUsize::new(0));
        let probe_removed = Arc::new(AtomicUsize::new(0));

        let mut catalog = controller_catalog();
        catalog.plugin(&plugin).expect("register plugin");
        let (ps, pa, pr) = (
            Arc::clone(&probe_snaps),
            Arc::clone(&probe_added),
            Arc::clone(&probe_removed),
        );
        catalog
            .scorer("probe-scorer", move || {
                Box::new(ProbeScorer {
                    snapshots: Arc::clone(&ps),
                    added: Arc::clone(&pa),
                    removed: Arc::clone(&pr),
                })
            })
            .expect("register probe scorer");

        let spec = parse_spec(
            "\
apiVersion: smg.policy/v1
plugins:
  shared-p: {}
view:
  labels: [lane=live, lane=trial]
profiles:
  current:
    score: [shared-p, probe-scorer]
    pick: best
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: current
    shadow: { labels: [lane=trial], percent: 100 }
",
            1,
            &catalog,
        );

        let store = MemoryStore::new();
        store.apply(spec).expect("apply gen 1");
        assert_eq!(
            probe_snaps.load(Ordering::Relaxed),
            2,
            "copy-local non-plugin stage must still receive its own snapshot"
        );
        assert_eq!(
            plugin.counts(),
            (1, 0, 0),
            "shared plugin must receive snapshot once across live and copies"
        );

        let id = store.upsert(worker("http://w1:8000")).id();
        assert_eq!(probe_added.load(Ordering::Relaxed), 2);
        assert_eq!(
            plugin.counts(),
            (1, 1, 0),
            "shared plugin must receive Added once across live and copies"
        );

        let row = store.row(id).expect("worker row");
        assert!(store.remove(id, row.revision).is_some());
        assert_eq!(probe_removed.load(Ordering::Relaxed), 2);
        assert_eq!(
            plugin.counts(),
            (1, 1, 1),
            "shared plugin must receive Removed once across live and copies"
        );
    }

    #[test]
    fn distinct_live_only_and_shared_plugins_and_reloads_keep_exact_membership_counts_in_controller(
    ) {
        let plugin_a = SharedPlugin::new("plugin-a", EventSet::of([EventKind::Membership]));
        let plugin_b = SharedPlugin::new("plugin-b", EventSet::of([EventKind::Membership]));
        let plugin_c = SharedPlugin::new("plugin-c", EventSet::of([EventKind::Membership]));

        let mut catalog = controller_catalog();
        catalog.plugin(&plugin_a).expect("register plugin-a");
        catalog.plugin(&plugin_b).expect("register plugin-b");
        catalog.plugin(&plugin_c).expect("register plugin-c");

        let gen1 = parse_spec(
            "\
apiVersion: smg.policy/v1
plugins:
  plugin-a: {}
  plugin-b: {}
view:
  labels: [lane=live, lane=trial]
profiles:
  live-only:
    score: [plugin-a]
    pick: best
  shadowed:
    score: [plugin-b]
    pick: best
bindings:
  - match: { model: \"small-*\" }
    labels: [lane=live]
    profile: live-only
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: shadowed
    shadow: { labels: [lane=trial], percent: 100 }
",
            1,
            &catalog,
        );

        let store = MemoryStore::new();
        store.apply(gen1).expect("apply gen 1");
        assert_eq!(plugin_a.counts(), (1, 0, 0));
        assert_eq!(plugin_b.counts(), (1, 0, 0));
        assert_eq!(plugin_c.counts(), (0, 0, 0));

        let w1 = store.upsert(worker("http://w1:8000")).id();
        assert_eq!(plugin_a.counts(), (1, 1, 0));
        assert_eq!(plugin_b.counts(), (1, 1, 0));

        // Gen 2 swaps shadowed plugin-b -> plugin-c while keeping live-only plugin-a.
        let gen2 = parse_spec(
            "\
apiVersion: smg.policy/v1
plugins:
  plugin-a: {}
  plugin-c: {}
view:
  labels: [lane=live, lane=trial]
profiles:
  live-only:
    score: [plugin-a]
    pick: best
  shadowed:
    score: [plugin-c]
    pick: best
bindings:
  - match: { model: \"small-*\" }
    labels: [lane=live]
    profile: live-only
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: shadowed
    shadow: { labels: [lane=trial], percent: 100 }
",
            2,
            &catalog,
        );
        store.apply(gen2).expect("apply gen 2");
        assert_eq!(
            plugin_a.counts(),
            (1, 1, 0),
            "kept live-only plugin-a gets no extra snapshot"
        );
        assert_eq!(
            plugin_b.counts(),
            (1, 1, 0),
            "dropped plugin-b stops receiving snapshots"
        );
        assert_eq!(
            plugin_c.counts(),
            (1, 0, 0),
            "new shared plugin-c receives one snapshot"
        );

        let _w2 = store.upsert(worker("http://w2:8000")).id();
        assert_eq!(plugin_a.counts(), (1, 2, 0));
        assert_eq!(plugin_b.counts(), (1, 1, 0));
        assert_eq!(plugin_c.counts(), (1, 1, 0));

        // Gen 3 removes shadow (plugin-c becomes live-only); Gen 4 re-adds shadow with plugin-c.
        let gen3 = parse_spec(
            "\
apiVersion: smg.policy/v1
plugins:
  plugin-c: {}
view:
  labels: [lane=live, lane=trial]
profiles:
  shadowed:
    score: [plugin-c]
    pick: best
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: shadowed
",
            3,
            &catalog,
        );
        store.apply(gen3).expect("apply gen 3");
        let row = store.row(w1).expect("worker row");
        assert!(store.remove(w1, row.revision).is_some());
        assert_eq!(plugin_c.counts(), (1, 1, 1));

        let gen4 = parse_spec(
            "\
apiVersion: smg.policy/v1
plugins:
  plugin-c: {}
view:
  labels: [lane=live, lane=trial]
profiles:
  shadowed:
    score: [plugin-c]
    pick: best
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: shadowed
    shadow: { labels: [lane=trial], percent: 100 }
",
            4,
            &catalog,
        );
        store.apply(gen4).expect("apply gen 4");
        let _w3 = store.upsert(worker("http://w3:8000")).id();
        assert_eq!(
            plugin_c.counts(),
            (1, 2, 1),
            "re-adding shadow must not duplicate membership or emit an extra snapshot"
        );
    }

    #[test]
    fn shared_plugin_in_live_only_and_shadowed_profiles_notifies_once() {
        let plugin = SharedPlugin::new("shared-p", EventSet::of([EventKind::Membership]));
        let mut catalog = controller_catalog();
        catalog.plugin(&plugin).expect("register plugin");

        let spec = parse_spec(
            "\
apiVersion: smg.policy/v1
plugins:
  shared-p: {}
view:
  labels: [lane=live, lane=trial]
profiles:
  alpha:
    score: [shared-p]
    pick: best
  beta:
    score: [shared-p]
    pick: best
bindings:
  - match: { model: \"small-*\" }
    labels: [lane=live]
    profile: alpha
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: beta
    shadow: { labels: [lane=trial], percent: 100 }
",
            1,
            &catalog,
        );

        let store = MemoryStore::new();
        store.apply(spec).expect("apply gen 1");
        let _ = store.upsert(worker("http://w1:8000"));
        assert_eq!(plugin.counts(), (1, 1, 0));
    }

    #[test]
    fn standalone_for_copies_build_preserves_shadow_plugin_membership_notifications() {
        let plugin = SharedPlugin::new("shadow-only", EventSet::of([EventKind::Membership]));
        let mut catalog = StageRegistry::builtin().holding_labels().sending_copies();
        catalog.plugin(&plugin).expect("register plugin");

        let doc: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
plugins:
  shadow-only: {}
view:
  labels: [lane=live, lane=trial]
profiles:
  current:
    score: [shadow-only]
    pick: best
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: current
    shadow: { labels: [lane=trial], percent: 100 }
",
        )
        .expect("valid policy");
        let copies = doc.for_copies().expect("shadow binding yields copies spec");
        let applied = AppliedSpec::validate_in(&copies, &catalog, &[]).expect("valid copies spec");
        applied
            .engine()
            .on_membership(&Membership::Added(WorkerId(1)));
        assert_eq!(plugin.counts(), (0, 1, 0));
    }

    #[test]
    fn copies_validator_deduplicates_shared_preserves_distinct_shadow_only_and_rolls_back_errors() {
        let live_only = SharedPlugin::new("live-a", EventSet::of([EventKind::Membership]));
        let shadow_only = SharedPlugin::new("shadow-b", EventSet::of([EventKind::Membership]));
        let shared_both = SharedPlugin::new(
            "shared-c",
            EventSet::of([EventKind::Membership, EventKind::Issued]),
        );

        let mut catalog = StageRegistry::builtin().holding_labels().sending_copies();
        catalog.plugin(&live_only).expect("register live-a");
        catalog.plugin(&shadow_only).expect("register shadow-b");
        catalog.plugin(&shared_both).expect("register shared-c");

        let live_doc: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
plugins:
  live-a: {}
  shared-c: {}
view:
  labels: [lane=live, lane=trial]
profiles:
  live-p:
    score: [live-a]
    pick: best
  shared-p:
    score: [shared-c]
    pick: best
bindings:
  - match: { model: \"small-*\" }
    labels: [lane=live]
    profile: live-p
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: shared-p
    shadow: { labels: [lane=trial], percent: 100 }
",
        )
        .expect("valid live policy");
        let live_spec = AppliedSpec::validate_in(&live_doc, &catalog, &[]).expect("valid live");
        let validate_copies = live_spec.copies_validator();

        // A failed copies build rolls back any shadow-only claim it added before failing.
        let broken_shadow_only: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
plugins:
  shadow-b: {}
profiles:
  shadow-p:
    score: [shadow-b]
    pick: best
bindings:
  - match: { model: \"*\" }
    profile: nonexistent-profile
",
        )
        .expect("parse broken shadow spec");
        assert!(validate_copies(&broken_shadow_only, &catalog, &[]).is_err());

        // First valid shadow-only build claims shadow-b; a second named-set build reuses the claim.
        let shadow_only_doc: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
plugins:
  shadow-b: {}
profiles:
  shadow-p:
    score: [shadow-b]
    pick: best
bindings:
  - match: { model: \"*\" }
    profile: shadow-p
",
        )
        .expect("parse shadow-only spec");
        let copy_set_1 = validate_copies(&shadow_only_doc, &catalog, &[]).expect("set 1 valid");
        let copy_set_2 = validate_copies(&shadow_only_doc, &catalog, &[]).expect("set 2 valid");

        let shared_copies_doc = live_doc.for_copies().expect("for_copies");
        let shared_copies = validate_copies(&shared_copies_doc, &catalog, &[]).expect("copies ok");
        assert!(live_spec.engine().hears().contains(EventKind::Membership));
        assert!(live_spec.engine().hears().contains(EventKind::Issued));
        assert!(!shared_copies
            .engine()
            .hears()
            .contains(EventKind::Membership));
        assert!(shared_copies.engine().hears().contains(EventKind::Issued));

        let word = Membership::Added(WorkerId(7));
        live_spec.engine().on_membership(&word);
        shared_copies.engine().on_membership(&word);
        copy_set_1.engine().on_membership(&word);
        copy_set_2.engine().on_membership(&word);

        assert_eq!(
            live_only.counts(),
            (0, 1, 0),
            "live-only plugin notified once"
        );
        assert_eq!(
            shadow_only.counts(),
            (0, 1, 0),
            "shadow-only plugin notified once across two sets"
        );
        assert_eq!(
            shared_both.counts(),
            (0, 1, 0),
            "shared plugin notified once"
        );
        let lease = Lease::default();
        let decision = shed(ShedReason::NoEndpoints, "test", 0, 1);
        live_spec.engine().on_decision_issued(&lease, &decision);
        shared_copies.engine().on_decision_issued(&lease, &decision);
        assert_eq!(
            shared_both.issued.load(Ordering::Relaxed),
            2,
            "non-membership lease events stay forwarded on both live and copy engines"
        );
    }

    #[test]
    fn two_distinct_shared_plugins_and_kept_reload_notify_each_once_in_controller() {
        let scorer_p = SharedPlugin::new("scorer-p", EventSet::of([EventKind::Membership]));
        let picker_p = SharedPlugin::new("picker-p", EventSet::of([EventKind::Membership]));
        let mut catalog = controller_catalog();
        catalog.plugin(&scorer_p).expect("register scorer-p");
        catalog.plugin(&picker_p).expect("register picker-p");

        let yaml = "\
apiVersion: smg.policy/v1
plugins:
  scorer-p: {}
  picker-p: {}
view:
  labels: [lane=live, lane=trial]
profiles:
  both:
    score: [scorer-p]
    pick: picker-p
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: both
    shadow: { labels: [lane=trial], percent: 100 }
";
        let store = MemoryStore::new();
        store
            .apply(parse_spec(yaml, 1, &catalog))
            .expect("apply gen 1");
        let _ = store.upsert(worker("http://w1:8000"));
        assert_eq!(scorer_p.counts(), (1, 1, 0));
        assert_eq!(picker_p.counts(), (1, 1, 0));

        store
            .apply(parse_spec(yaml, 2, &catalog))
            .expect("apply gen 2");
        let _ = store.upsert(worker("http://w2:8000"));
        assert_eq!(scorer_p.counts(), (1, 2, 0));
        assert_eq!(picker_p.counts(), (1, 2, 0));
    }

    fn shadow_only_copies() -> (
        Arc<SharedPlugin>,
        Arc<StageRegistry>,
        PolicySpec,
        PolicySpec,
    ) {
        let shadow_only = SharedPlugin::new("shadow-b", EventSet::of([EventKind::Membership]));
        let mut catalog = StageRegistry::builtin().holding_labels().sending_copies();
        catalog.plugin(&shadow_only).expect("register shadow-b");
        let live_doc: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
profiles:
  p: { pick: random }
bindings:
  - match: { model: \"*\" }
    profile: p
",
        )
        .expect("parse live spec");
        let valid_doc: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
plugins:
  shadow-b: {}
profiles:
  shadow-p:
    score: [shadow-b]
    pick: best
bindings:
  - match: { model: \"*\" }
    profile: shadow-p
",
        )
        .expect("parse valid spec");
        (shadow_only, Arc::new(catalog), live_doc, valid_doc)
    }

    #[test]
    fn concurrent_failing_and_succeeding_copies_builds_keep_shadow_only_observer() {
        let (_, catalog, live_doc, valid_doc) = shadow_only_copies();
        let broken_doc: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
plugins:
  shadow-b: {}
profiles:
  shadow-p:
    score: [shadow-b]
    pick: best
bindings:
  - match: { model: \"*\" }
    profile: nonexistent-profile
",
        )
        .expect("parse broken spec");

        for _ in 0..8 {
            let live_spec =
                AppliedSpec::validate_in(&live_doc, &catalog, &[]).expect("valid live spec");
            let v_a = live_spec.copies_validator();
            let v_b = live_spec.copies_validator();
            let gate = Arc::new(std::sync::Barrier::new(2));

            let (c_a, g_a, d_a) = (Arc::clone(&catalog), Arc::clone(&gate), broken_doc.clone());
            let failing = std::thread::spawn(move || {
                g_a.wait();
                assert!(v_a(&d_a, &c_a, &[]).is_err());
            });

            gate.wait();
            let valid = v_b(&valid_doc, &catalog, &[]).expect("valid copies spec");
            failing.join().expect("failing thread");
            assert!(
                valid.engine().hears().contains(EventKind::Membership),
                "successful shadow-only build must retain its membership observer"
            );
        }
    }

    #[test]
    fn concurrent_succeeding_copies_builds_keep_one_shadow_only_observer() {
        let (shadow_only, catalog, live_doc, valid_doc) = shadow_only_copies();

        for i in 1..=8 {
            let live_spec =
                AppliedSpec::validate_in(&live_doc, &catalog, &[]).expect("valid live spec");
            let v_a = live_spec.copies_validator();
            let v_b = live_spec.copies_validator();
            let gate = Arc::new(std::sync::Barrier::new(2));

            let (c_b, g_b, d_b) = (Arc::clone(&catalog), Arc::clone(&gate), valid_doc.clone());
            let other = std::thread::spawn(move || {
                g_b.wait();
                v_b(&d_b, &c_b, &[]).expect("valid copies spec")
            });

            gate.wait();
            let here = v_a(&valid_doc, &catalog, &[]).expect("valid copies spec");
            let there = other.join().expect("other thread");
            assert!(
                here.engine().hears().contains(EventKind::Membership)
                    ^ there.engine().hears().contains(EventKind::Membership),
                "exactly one of two live copies from independent validators observes membership"
            );
            let word = Membership::Added(WorkerId(i));
            here.engine().on_membership(&word);
            there.engine().on_membership(&word);
            assert_eq!(shadow_only.counts(), (0, i as usize, 0));
        }
    }

    #[test]
    fn shadow_only_copy_teardown_and_rebuild_from_same_live_spec_reclaims_membership() {
        let live_only = SharedPlugin::new("live-a", EventSet::of([EventKind::Membership]));
        let shadow_only = SharedPlugin::new("shadow-b", EventSet::of([EventKind::Membership]));
        let mut catalog = StageRegistry::builtin().holding_labels().sending_copies();
        catalog.plugin(&live_only).expect("register live-a");
        catalog.plugin(&shadow_only).expect("register shadow-b");

        let plugin_live_doc: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
plugins:
  live-a: {}
profiles:
  live-p:
    score: [live-a]
    pick: best
bindings:
  - match: { model: \"*\" }
    profile: live-p
",
        )
        .expect("parse plugin live spec");
        let plain_live_doc: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
profiles:
  p: { pick: random }
bindings:
  - match: { model: \"*\" }
    profile: p
",
        )
        .expect("parse plugin-free live spec");
        let shadow_only_doc: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
plugins:
  shadow-b: {}
profiles:
  shadow-p:
    score: [shadow-b]
    pick: best
bindings:
  - match: { model: \"*\" }
    profile: shadow-p
",
        )
        .expect("parse shadow-only spec");

        let mut expected_added = 0;
        for live_doc in [&plugin_live_doc, &plain_live_doc] {
            let live_spec =
                AppliedSpec::validate_in(live_doc, &catalog, &[]).expect("valid live spec");
            let v1 = live_spec.copies_validator();
            let copy1 = v1(&shadow_only_doc, &catalog, &[]).expect("initial copy build");
            assert!(copy1.engine().hears().contains(EventKind::Membership));
            expected_added += 1;
            copy1
                .engine()
                .on_membership(&Membership::Added(WorkerId(expected_added as u64)));
            assert_eq!(shadow_only.counts(), (0, expected_added, 0));

            // Retire both the copy engine and its validator, then rebuild from the same live spec.
            drop(copy1);
            drop(v1);

            let v2 = live_spec.copies_validator();
            let copy2 = v2(&shadow_only_doc, &catalog, &[]).expect("rebuilt copy build");
            assert!(
                copy2.engine().hears().contains(EventKind::Membership),
                "replacement copy after teardown must reclaim shadow-only membership observer"
            );
            let v3 = live_spec.copies_validator();
            let copy3 = v3(&shadow_only_doc, &catalog, &[]).expect("second concurrent copy");
            assert!(
                !copy3.engine().hears().contains(EventKind::Membership),
                "second live copy must still deduplicate while rebuilt copy holds the claim"
            );
            expected_added += 1;
            let word = Membership::Added(WorkerId(expected_added as u64));
            copy2.engine().on_membership(&word);
            copy3.engine().on_membership(&word);
            assert_eq!(shadow_only.counts(), (0, expected_added, 0));
        }
    }

    #[test]
    fn kept_profile_reload_preserves_live_membership_claim_for_copies_validator() {
        let shared = SharedPlugin::new("shared-p", EventSet::of([EventKind::Membership]));
        let live_a = SharedPlugin::new("live-a", EventSet::of([EventKind::Membership]));
        let live_b = SharedPlugin::new("live-b", EventSet::of([EventKind::Membership]));
        let mut catalog = StageRegistry::builtin().holding_labels().sending_copies();
        catalog.plugin(&shared).expect("register shared-p");
        catalog.plugin(&live_a).expect("register live-a");
        catalog.plugin(&live_b).expect("register live-b");

        let make_doc = |live_plugin: &str, generation: u64| -> PolicySpec {
            let mut doc: PolicySpec = serde_yaml::from_str(&format!(
                "\
apiVersion: smg.policy/v1
plugins:
  shared-p: {{}}
  {live_plugin}: {{}}
view:
  labels: [lane=live, lane=trial]
profiles:
  live-only:
    score: [{live_plugin}]
    pick: best
  shadowed:
    score: [shared-p]
    pick: best
bindings:
  - match: {{ model: \"small-*\" }}
    labels: [lane=live]
    profile: live-only
  - match: {{ model: \"*\" }}
    labels: [lane=live]
    profile: shadowed
    shadow: {{ labels: [lane=trial], percent: 100 }}
"
            ))
            .expect("parse policy");
            doc.generation = generation;
            doc
        };

        let doc1 = make_doc("live-a", 1);
        let doc2 = make_doc("live-b", 2);
        let spec1 = AppliedSpec::validate_in(&doc1, &catalog, &[]).expect("gen 1");
        let engine = InProcess::new(spec1);
        let spec2 = AppliedSpec::validate_in(&doc2, &catalog, &[]).expect("gen 2");
        let validate_copies = spec2.copies_validator();
        engine.apply(spec2).expect("apply gen 2 keeping shadowed");

        let copies_doc = doc2.for_copies().expect("for_copies");
        let copy = validate_copies(&copies_doc, &catalog, &[]).expect("copies build");
        assert!(
            !copy.engine().hears().contains(EventKind::Membership),
            "copy built after kept-profile reload must not duplicate retained live observer"
        );
        let word = Membership::Added(WorkerId(42));
        engine.spec().engine().on_membership(&word);
        copy.engine().on_membership(&word);
        assert_eq!(shared.counts(), (0, 1, 0));
    }

    #[test]
    fn startup_copies_validator_deduplicates_lazy_copy_after_rebuilt_live_reload() {
        let shared = SharedPlugin::new("shared-p", EventSet::of([EventKind::Membership]));
        let mut catalog = StageRegistry::builtin().holding_labels().sending_copies();
        catalog.plugin(&shared).expect("register shared-p");

        let make_doc = |live_weight: f64, generation: u64| -> PolicySpec {
            let mut doc: PolicySpec = serde_yaml::from_str(&format!(
                "\
apiVersion: smg.policy/v1
plugins:
  shared-p: {{}}
profiles:
  a-live:
    score:
      - shared-p: {{ weight: {live_weight} }}
    pick: best
  b-shadow:
    score: [shared-p]
    pick: best
bindings:
  - match: {{ model: \"small-*\" }}
    profile: a-live
  - match: {{ model: \"*\" }}
    profile: b-shadow
    shadow: {{ percent: 100 }}
"
            ))
            .expect("parse policy");
            doc.generation = generation;
            doc
        };

        let doc1 = make_doc(1.0, 1);
        let doc2 = make_doc(2.0, 2);
        let doc3 = make_doc(3.0, 3);
        assert_eq!(
            doc1.for_copies().expect("gen 1 copies").digest().ok(),
            doc2.for_copies().expect("gen 2 copies").digest().ok()
        );

        let spec1 = AppliedSpec::validate_in(&doc1, &catalog, &[]).expect("gen 1");
        let validate_copies = spec1.copies_validator();
        let engine = InProcess::new(spec1);

        let spec2 = AppliedSpec::validate_in(&doc2, &catalog, &[]).expect("gen 2");
        engine.apply(spec2).expect("apply gen 2 rebuilding a-live");

        let copies_doc = doc2.for_copies().expect("for_copies");
        let copy1 = validate_copies(&copies_doc, &catalog, &[]).expect("lazy copy after gen 2");
        assert!(
            !copy1.engine().hears().contains(EventKind::Membership),
            "lazy copy built via startup validator after rebuilt live reload must not claim membership"
        );
        let word1 = Membership::Added(WorkerId(101));
        engine.spec().engine().on_membership(&word1);
        copy1.engine().on_membership(&word1);
        assert_eq!(shared.counts(), (0, 1, 0));

        let spec3 = AppliedSpec::validate_in(&doc3, &catalog, &[]).expect("gen 3");
        engine.apply(spec3).expect("apply gen 3 rebuilding a-live");
        let copy2 = validate_copies(&copies_doc, &catalog, &[]).expect("lazy copy after gen 3");
        assert!(
            !copy2.engine().hears().contains(EventKind::Membership),
            "lazy copy built via startup validator after second rebuilt reload must not claim membership"
        );
        let word2 = Membership::Added(WorkerId(102));
        engine.spec().engine().on_membership(&word2);
        copy1.engine().on_membership(&word2);
        copy2.engine().on_membership(&word2);
        assert_eq!(shared.counts(), (0, 2, 0));

        // Plugin-free startup live spec followed by a reload that introduces `shared-p` in live.
        let mut plain_doc: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
profiles:
  p: { pick: random }
bindings:
  - match: { model: \"*\" }
    profile: p
",
        )
        .expect("parse plain gen 1");
        plain_doc.generation = 1;
        let plain_spec = AppliedSpec::validate_in(&plain_doc, &catalog, &[]).expect("plain gen 1");
        let plain_validator = plain_spec.copies_validator();
        let plain_engine = InProcess::new(plain_spec);
        let live_spec2 = AppliedSpec::validate_in(&doc2, &catalog, &[]).expect("live gen 2");
        plain_engine.apply(live_spec2).expect("apply live gen 2");
        let copy3 = plain_validator(&copies_doc, &catalog, &[]).expect("copy via plain validator");
        assert!(
            !copy3.engine().hears().contains(EventKind::Membership),
            "startup validator from plugin-free live spec must see plugins added by later reloads"
        );
        let word3 = Membership::Added(WorkerId(103));
        plain_engine.spec().engine().on_membership(&word3);
        copy3.engine().on_membership(&word3);
        assert_eq!(shared.counts(), (0, 3, 0));
    }

    #[test]
    fn concurrent_copy_build_during_kept_profile_apply_cannot_steal_live_claim() {
        type DropHook = Arc<parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>>;

        struct DropHookScorer(DropHook);

        impl std::fmt::Debug for DropHookScorer {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("DropHookScorer")
            }
        }

        impl Lifecycle for DropHookScorer {}

        impl Scorer for DropHookScorer {
            fn name(&self) -> &'static str {
                "drop-hook"
            }

            fn score(
                &self,
                _: &RequestFacts<'_>,
                _: &[Candidate],
                _: &[u32],
                _: &mut [f32],
            ) -> TieBand {
                TieBand::NORMALIZED
            }
        }

        impl Drop for DropHookScorer {
            fn drop(&mut self) {
                if let Some(hook) = self.0.lock().take() {
                    hook();
                }
            }
        }

        let shared = SharedPlugin::new("shared-p", EventSet::of([EventKind::Membership]));
        let live_a = SharedPlugin::new("live-a", EventSet::of([EventKind::Membership]));
        let live_b = SharedPlugin::new("live-b", EventSet::of([EventKind::Membership]));
        let hook: DropHook = Arc::new(parking_lot::Mutex::new(None));
        let mut catalog = StageRegistry::builtin().holding_labels().sending_copies();
        catalog.plugin(&shared).expect("register shared-p");
        catalog.plugin(&live_a).expect("register live-a");
        catalog.plugin(&live_b).expect("register live-b");
        let hook_ref = Arc::clone(&hook);
        catalog
            .scorer("drop-hook", move || {
                Box::new(DropHookScorer(Arc::clone(&hook_ref)))
            })
            .expect("register drop-hook");
        let catalog = Arc::new(catalog);

        let make_doc = |live_plugin: &str, generation: u64| -> PolicySpec {
            let mut doc: PolicySpec = serde_yaml::from_str(&format!(
                "\
apiVersion: smg.policy/v1
plugins:
  shared-p: {{}}
  {live_plugin}: {{}}
view:
  labels: [lane=live, lane=trial]
profiles:
  live-only:
    score: [{live_plugin}]
    pick: best
  shadowed:
    score: [shared-p, drop-hook]
    pick: best
bindings:
  - match: {{ model: \"small-*\" }}
    labels: [lane=live]
    profile: live-only
  - match: {{ model: \"*\" }}
    labels: [lane=live]
    profile: shadowed
    shadow: {{ labels: [lane=trial], percent: 100 }}
"
            ))
            .expect("parse policy");
            doc.generation = generation;
            doc
        };

        let doc1 = make_doc("live-a", 1);
        let doc2 = make_doc("live-b", 2);
        let copies_doc = doc2.for_copies().expect("for_copies");
        let spec1 = AppliedSpec::validate_in(&doc1, &catalog, &[]).expect("gen 1");
        let engine = InProcess::new(spec1);
        let spec2 = AppliedSpec::validate_in(&doc2, &catalog, &[]).expect("gen 2");
        let validate_copies = spec2.copies_validator();

        let raced_copy: Arc<parking_lot::Mutex<Option<(AppliedSpec, bool)>>> =
            Arc::new(parking_lot::Mutex::new(None));
        let built_slot = Arc::clone(&raced_copy);
        let race_catalog = Arc::clone(&catalog);
        let race_doc = copies_doc.clone();
        // Fires inside `Engine::keep_from` right after `spec2`'s incoming `shared-p` scorer drops.
        *hook.lock() = Some(Box::new(move || {
            let copy = std::thread::spawn(move || {
                validate_copies(&race_doc, &race_catalog, &[]).expect("concurrent copy build")
            })
            .join()
            .expect("concurrent copy thread");
            let owned_in_window = copy.engine().hears().contains(EventKind::Membership);
            copy.engine()
                .on_membership(&Membership::Added(WorkerId(76)));
            *built_slot.lock() = Some((copy, owned_in_window));
        }));

        engine.apply(spec2).expect("apply gen 2 keeping shadowed");
        let (copy, owned_in_window) = raced_copy
            .lock()
            .take()
            .expect("drop hook ran during Engine::keep_from");
        assert!(
            !owned_in_window,
            "copy built during kept-profile apply must not own membership inside the keep_from window"
        );
        assert_eq!(
            shared.counts(),
            (0, 0, 0),
            "in-window dispatch on raced copy must not duplicate membership"
        );
        assert!(
            !copy.engine().hears().contains(EventKind::Membership),
            "copy built during kept-profile apply must not steal the retained live observer claim"
        );
        let word = Membership::Added(WorkerId(77));
        engine.spec().engine().on_membership(&word);
        copy.engine().on_membership(&word);
        assert_eq!(shared.counts(), (0, 1, 0));
    }

    #[test]
    fn retired_live_generation_snapshot_does_not_silence_shadow_plugin() {
        let p1 = SharedPlugin::new("shared-p", EventSet::of([EventKind::Membership]));
        let p2 = SharedPlugin::new("shared-p", EventSet::of([EventKind::Membership]));
        let mut cat1 = StageRegistry::builtin().holding_labels().sending_copies();
        cat1.plugin(&p1).expect("register p1");
        let mut cat2 = StageRegistry::builtin().holding_labels().sending_copies();
        cat2.plugin(&p2).expect("register p2");

        let make_doc = |generation: u64| -> PolicySpec {
            let mut doc: PolicySpec = serde_yaml::from_str(
                "\
apiVersion: smg.policy/v1
plugins:
  shared-p: {}
view:
  labels: [lane=live, lane=trial]
profiles:
  shadowed:
    score: [shared-p]
    pick: best
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: shadowed
    shadow: { labels: [lane=trial], percent: 100 }
",
            )
            .expect("parse policy");
            doc.generation = generation;
            doc
        };

        let doc1 = make_doc(1);
        let doc2 = make_doc(2);
        let copies_doc = doc2.for_copies().expect("for_copies");
        let spec1 = AppliedSpec::validate_in(&doc1, &cat1, &[]).expect("gen 1");
        let engine = InProcess::new(spec1);
        let old = engine.spec();

        let spec2 = AppliedSpec::validate_in(&doc2, &cat2, &[]).expect("gen 2");
        engine
            .apply(spec2)
            .expect("apply gen 2 with replacement plugin instance");

        let copy = engine.spec().copies_validator()(&copies_doc, &cat1, &[]).expect("copy build");
        assert!(
            copy.engine().hears().contains(EventKind::Membership),
            "retired live snapshot must not silence a shadow plugin bound to the prior instance"
        );
        engine.joined("http://w1:8000");
        copy.engine()
            .on_membership(&Membership::Added(WorkerId(11)));
        assert_eq!(p1.counts(), (0, 1, 0));
        assert_eq!(p2.counts(), (0, 1, 0));

        drop(old);
        engine.joined("http://w2:8000");
        copy.engine()
            .on_membership(&Membership::Added(WorkerId(12)));
        assert_eq!(p1.counts(), (0, 2, 0));
        assert_eq!(p2.counts(), (0, 2, 0));
    }

    #[test]
    fn copy_profile_reuse_preserves_rebuilt_membership_observer_when_first_profile_drops_plugin() {
        let p_live = SharedPlugin::new("shared-p", EventSet::of([EventKind::Membership]));
        let p_copy = SharedPlugin::new("shared-p", EventSet::of([EventKind::Membership]));
        let mut cat_live = StageRegistry::builtin().holding_labels().sending_copies();
        cat_live.plugin(&p_live).expect("register live shared-p");
        let mut cat_copy = StageRegistry::builtin().holding_labels().sending_copies();
        cat_copy.plugin(&p_copy).expect("register copy shared-p");

        let doc1: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
generation: 1
plugins:
  shared-p: {}
view:
  labels: [lane=live, lane=trial]
profiles:
  a:
    score: [shared-p]
    pick: best
  b:
    score: [shared-p]
    pick: best
bindings:
  - match: { model: \"a-*\" }
    labels: [lane=live]
    profile: a
    shadow: { labels: [lane=trial], percent: 100 }
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: b
    shadow: { labels: [lane=trial], percent: 100 }
",
        )
        .expect("parse gen 1");
        let doc2: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
generation: 2
plugins:
  shared-p: {}
view:
  labels: [lane=live, lane=trial]
profiles:
  a:
    pick: random
  b:
    score: [shared-p]
    pick: best
bindings:
  - match: { model: \"a-*\" }
    labels: [lane=live]
    profile: a
    shadow: { labels: [lane=trial], percent: 100 }
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: b
    shadow: { labels: [lane=trial], percent: 100 }
",
        )
        .expect("parse gen 2");

        let live_spec1 = AppliedSpec::validate_in(&doc1, &cat_live, &[]).expect("live gen 1");
        let copy_spec1 = live_spec1.copies_validator()(
            &doc1.for_copies().expect("copies gen 1"),
            &cat_copy,
            &[],
        )
        .expect("copy gen 1");
        let live_engine = InProcess::new(live_spec1);
        let copy_engine = InProcess::new(copy_spec1);

        let live_spec2 = AppliedSpec::validate_in(&doc2, &cat_live, &[]).expect("live gen 2");
        live_engine.apply(live_spec2).expect("apply live gen 2");
        let copy_spec2 = live_engine.spec().copies_validator()(
            &doc2.for_copies().expect("copies gen 2"),
            &cat_copy,
            &[],
        )
        .expect("copy gen 2");
        copy_engine.apply(copy_spec2).expect("apply copy gen 2");

        assert!(
            copy_engine
                .spec()
                .engine()
                .hears()
                .contains(EventKind::Membership),
            "rebuilt profile b must retain its copy membership observer across profile reuse"
        );
        live_engine.joined("http://w1:8000");
        copy_engine.joined("http://w1:8000");
        assert_eq!(p_live.counts(), (0, 1, 0));
        assert_eq!(p_copy.counts(), (0, 1, 0));
    }

    #[test]
    fn retiring_owning_copy_hands_membership_to_surviving_shadow_only_copy() {
        let live_only = SharedPlugin::new("live-a", EventSet::of([EventKind::Membership]));
        let shadow_only = SharedPlugin::new("shadow-b", EventSet::of([EventKind::Membership]));
        let mut catalog = StageRegistry::builtin().holding_labels().sending_copies();
        catalog.plugin(&live_only).expect("register live-a");
        catalog.plugin(&shadow_only).expect("register shadow-b");

        let plugin_live_doc: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
plugins:
  live-a: {}
profiles:
  live-p:
    score: [live-a]
    pick: best
bindings:
  - match: { model: \"*\" }
    profile: live-p
",
        )
        .expect("parse plugin live spec");
        let plain_live_doc: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
profiles:
  p: { pick: random }
bindings:
  - match: { model: \"*\" }
    profile: p
",
        )
        .expect("parse plain live spec");
        let shadow_only_doc: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
plugins:
  shadow-b: {}
profiles:
  shadow-p:
    score: [shadow-b]
    pick: best
bindings:
  - match: { model: \"*\" }
    profile: shadow-p
",
        )
        .expect("parse shadow-only spec");

        let mut expected_added = 0;
        for live_doc in [&plugin_live_doc, &plain_live_doc] {
            let live_spec =
                AppliedSpec::validate_in(live_doc, &catalog, &[]).expect("valid live spec");
            let copy1 =
                live_spec.copies_validator()(&shadow_only_doc, &catalog, &[]).expect("copy1 build");
            let copy2 =
                live_spec.copies_validator()(&shadow_only_doc, &catalog, &[]).expect("copy2 build");
            let copy3 =
                live_spec.copies_validator()(&shadow_only_doc, &catalog, &[]).expect("copy3 build");
            assert!(copy1.engine().hears().contains(EventKind::Membership));
            assert!(!copy2.engine().hears().contains(EventKind::Membership));
            assert!(!copy3.engine().hears().contains(EventKind::Membership));

            expected_added += 1;
            let w1 = Membership::Added(WorkerId(expected_added as u64));
            copy1.engine().on_membership(&w1);
            copy2.engine().on_membership(&w1);
            copy3.engine().on_membership(&w1);
            assert_eq!(shadow_only.counts(), (0, expected_added, 0));

            // Retire owning copy1 while copy2 and copy3 survive: ownership hands off to copy2.
            drop(copy1);
            assert!(
                copy2.engine().hears().contains(EventKind::Membership),
                "surviving copy2 must inherit membership ownership when owning copy1 drops"
            );
            assert!(
                !copy3.engine().hears().contains(EventKind::Membership),
                "only one surviving copy may own membership after handoff"
            );
            expected_added += 1;
            let w2 = Membership::Added(WorkerId(expected_added as u64));
            copy2.engine().on_membership(&w2);
            copy3.engine().on_membership(&w2);
            assert_eq!(shadow_only.counts(), (0, expected_added, 0));

            // Retire standby copy3 while copy2 owns, then build copy4 and retire copy2.
            drop(copy3);
            let copy4 =
                live_spec.copies_validator()(&shadow_only_doc, &catalog, &[]).expect("copy4 build");
            assert!(!copy4.engine().hears().contains(EventKind::Membership));
            drop(copy2);
            assert!(
                copy4.engine().hears().contains(EventKind::Membership),
                "surviving copy4 must inherit membership ownership when copy2 drops"
            );
            expected_added += 1;
            let w3 = Membership::Added(WorkerId(expected_added as u64));
            copy4.engine().on_membership(&w3);
            assert_eq!(shadow_only.counts(), (0, expected_added, 0));
        }
    }

    #[test]
    fn dropping_or_retiring_owning_copy_engine_hands_membership_to_survivor() {
        let shadow_only = SharedPlugin::new("shadow-b", EventSet::of([EventKind::Membership]));
        let mut catalog = StageRegistry::builtin().holding_labels().sending_copies();
        catalog.plugin(&shadow_only).expect("register shadow-b");

        let plain_live_doc: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
profiles:
  p: { pick: random }
bindings:
  - match: { model: \"*\" }
    profile: p
",
        )
        .expect("parse plain live");
        let shadow_only_doc: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
plugins:
  shadow-b: {}
profiles:
  shadow-p:
    score: [shadow-b]
    pick: best
bindings:
  - match: { model: \"*\" }
    profile: shadow-p
",
        )
        .expect("parse shadow-only");

        let live_spec =
            AppliedSpec::validate_in(&plain_live_doc, &catalog, &[]).expect("valid live");
        let validate = live_spec.copies_validator();
        let copy1 = validate(&shadow_only_doc, &catalog, &[]).expect("copy1");
        let copy2 = validate(&shadow_only_doc, &catalog, &[]).expect("copy2");
        let first = InProcess::new(copy1);
        let second = InProcess::new(copy2);

        let _ = first.limits_rates();
        drop(first);
        second.joined("http://w1:8000");
        assert_eq!(
            shadow_only.counts(),
            (0, 1, 0),
            "dropping an owning copy engine must retire its claim even while thread-local KEPT holds its snapshot"
        );

        let copy3 = validate(&shadow_only_doc, &catalog, &[]).expect("copy3");
        let third = InProcess::new(copy3);
        second.retire();
        third.joined("http://w2:8000");
        assert_eq!(
            shadow_only.counts(),
            (0, 2, 0),
            "retiring an owning copy engine must release its claim before its last Arc drops"
        );
    }

    #[test]
    fn plugin_free_reload_links_uninitialized_claim_registry_across_validators() {
        let shadow_only = SharedPlugin::new("shadow-b", EventSet::of([EventKind::Membership]));
        let mut catalog = StageRegistry::builtin().holding_labels().sending_copies();
        catalog.plugin(&shadow_only).expect("register shadow-b");

        let make_plain = |generation: u64| -> PolicySpec {
            let mut doc: PolicySpec = serde_yaml::from_str(
                "\
apiVersion: smg.policy/v1
profiles:
  p: { pick: random }
bindings:
  - match: { model: \"*\" }
    profile: p
",
            )
            .expect("parse plain");
            doc.generation = generation;
            doc
        };
        let shadow_only_doc: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
plugins:
  shadow-b: {}
profiles:
  shadow-p:
    score: [shadow-b]
    pick: best
bindings:
  - match: { model: \"*\" }
    profile: shadow-p
",
        )
        .expect("parse shadow-only");

        let spec1 = AppliedSpec::validate_in(&make_plain(1), &catalog, &[]).expect("gen 1");
        let engine = InProcess::new(spec1);
        let old = engine.spec();
        let spec2 = AppliedSpec::validate_in(&make_plain(2), &catalog, &[]).expect("gen 2");
        engine.apply(spec2).expect("apply plugin-free gen 2");

        let copy1 = old.copies_validator()(&shadow_only_doc, &catalog, &[]).expect("old copy");
        let copy2 =
            engine.spec().copies_validator()(&shadow_only_doc, &catalog, &[]).expect("cur copy");
        assert!(
            copy1.engine().hears().contains(EventKind::Membership)
                ^ copy2.engine().hears().contains(EventKind::Membership),
            "validators from before and after a plugin-free reload must share one claim hub"
        );
        let w1 = Membership::Added(WorkerId(1));
        copy1.engine().on_membership(&w1);
        copy2.engine().on_membership(&w1);
        assert_eq!(shadow_only.counts(), (0, 1, 0));

        drop(copy1);
        copy2
            .engine()
            .on_membership(&Membership::Added(WorkerId(2)));
        assert_eq!(shadow_only.counts(), (0, 2, 0));
    }

    #[test]
    fn unchanged_copy_profile_keeps_local_stage_state_across_reload_when_copy_owns_claim() {
        #[derive(Debug, Default)]
        struct CursorScorer(AtomicUsize);

        impl Lifecycle for CursorScorer {}

        impl Scorer for CursorScorer {
            fn name(&self) -> &'static str {
                "cursor"
            }

            fn score(
                &self,
                _: &RequestFacts<'_>,
                _: &[Candidate],
                kept: &[u32],
                out: &mut [f32],
            ) -> TieBand {
                let turn = self.0.fetch_add(1, Ordering::Relaxed) % kept.len();
                out.fill(0.0);
                out[turn] = 1.0;
                TieBand::NORMALIZED
            }
        }

        let p_live = SharedPlugin::new("shared-p", EventSet::of([EventKind::Membership]));
        let p_copy = SharedPlugin::new("shared-p", EventSet::of([EventKind::Membership]));
        let mut cat_live = StageRegistry::builtin().holding_labels().sending_copies();
        cat_live.plugin(&p_live).expect("register live shared-p");
        cat_live
            .scorer("cursor", || Box::new(CursorScorer::default()))
            .expect("register live cursor");
        let mut cat_copy = StageRegistry::builtin().holding_labels().sending_copies();
        cat_copy.plugin(&p_copy).expect("register copy shared-p");
        cat_copy
            .scorer("cursor", || Box::new(CursorScorer::default()))
            .expect("register copy cursor");

        let make_doc = |generation: u64| -> PolicySpec {
            let mut doc: PolicySpec = serde_yaml::from_str(
                "\
apiVersion: smg.policy/v1
plugins:
  shared-p: {}
profiles:
  shadowed:
    score: [shared-p, cursor]
    pick: best
bindings:
  - match: { model: \"*\" }
    profile: shadowed
    shadow: { percent: 100 }
",
            )
            .expect("parse policy");
            doc.generation = generation;
            doc
        };

        let doc1 = make_doc(1);
        let live_spec1 = AppliedSpec::validate_in(&doc1, &cat_live, &[]).expect("live gen 1");
        let copy_spec1 = live_spec1.copies_validator()(
            &doc1.for_copies().expect("copies gen 1"),
            &cat_copy,
            &[],
        )
        .expect("copy gen 1");
        let copy_engine = InProcess::new(copy_spec1);

        let workers = [
            Candidate::ready(0, WorkerId(10), Role::Single),
            Candidate::ready(1, WorkerId(20), Role::Single),
        ];
        let decide_once = |engine: &InProcess| -> WorkerId {
            let spec = engine.spec();
            let mut scratch = Scratch::default();
            let decision = spec.engine().decide(
                &RequestFacts {
                    model: "m",
                    ..RequestFacts::default()
                },
                &PoolFacts::default(),
                &workers,
                &Constraints::default(),
                &mut scratch,
            );
            decision
                .pick()
                .expect("picked")
                .targets
                .first()
                .expect("target")
                .id
        };

        let profile_before = Arc::clone(&copy_engine.spec().engine().profiles()[0]);
        assert_eq!(decide_once(&copy_engine), WorkerId(10));

        let doc2 = make_doc(2);
        let copy_spec2 = live_spec1.copies_validator()(
            &doc2.for_copies().expect("copies gen 2"),
            &cat_copy,
            &[],
        )
        .expect("copy gen 2");
        copy_engine.apply(copy_spec2).expect("apply copy gen 2");

        assert!(
            Arc::ptr_eq(&profile_before, &copy_engine.spec().engine().profiles()[0]),
            "unchanged copy profile owning a membership claim must be kept across reload"
        );
        assert_eq!(
            decide_once(&copy_engine),
            WorkerId(20),
            "kept copy profile must retain local scorer state across reload"
        );
        copy_engine.joined("http://w1:8000");
        assert_eq!(p_copy.counts(), (0, 1, 0));

        let doc3 = make_doc(3);
        let copy_spec3 = live_spec1.copies_validator()(
            &doc3.for_copies().expect("copies gen 3"),
            &cat_copy,
            &[],
        )
        .expect("copy gen 3");
        copy_engine.apply(copy_spec3).expect("apply copy gen 3");
        assert!(Arc::ptr_eq(
            &profile_before,
            &copy_engine.spec().engine().profiles()[0]
        ));
        assert_eq!(decide_once(&copy_engine), WorkerId(10));
        copy_engine.joined("http://w2:8000");
        assert_eq!(p_copy.counts(), (0, 2, 0));
    }

    #[test]
    fn removing_profile_with_panicking_forwards_to_completes_apply_and_retires_claim() {
        #[derive(Debug)]
        struct PanicsInForwardsTo(Arc<AtomicBool>, Arc<AtomicBool>);

        impl Lifecycle for PanicsInForwardsTo {
            fn forwards_to<'a>(&'a self, _: &mut Forwarding<'a>) {
                panic!("forwards_to must not run during claim retirement")
            }

            fn hears(&self) -> EventSet {
                assert!(
                    !self.0.load(Ordering::Acquire),
                    "hears must not run during claim retirement"
                );
                EventSet::NONE
            }

            fn stable_hears(&self) -> EventSet {
                assert!(
                    !self.0.load(Ordering::Acquire),
                    "stable_hears must not run during claim retirement"
                );
                EventSet::NONE
            }

            fn keeps_loads(&self) -> bool {
                assert!(
                    !self.0.load(Ordering::Acquire),
                    "keeps_loads must not run during claim retirement"
                );
                false
            }

            fn needs_lifecycle(&self) -> bool {
                assert!(
                    !self.0.load(Ordering::Acquire),
                    "needs_lifecycle must not run during claim retirement"
                );
                false
            }

            fn lasting_part(&self) -> Option<&dyn Lifecycle> {
                assert!(
                    !self.1.load(Ordering::Acquire),
                    "lasting_part must not run during engine teardown"
                );
                None
            }

            fn on_membership(&self, _: &Membership<'_>) {
                assert!(
                    !self.0.load(Ordering::Acquire),
                    "on_membership must not run during claim retirement"
                );
            }

            fn on_signal(&self, _: &Signal<'_>) {
                assert!(
                    !self.0.load(Ordering::Acquire),
                    "on_signal must not run during claim retirement"
                );
            }
        }

        impl Scorer for PanicsInForwardsTo {
            fn name(&self) -> &'static str {
                "panic-forwards"
            }

            fn score(
                &self,
                _: &RequestFacts<'_>,
                _: &[Candidate],
                _: &[u32],
                _: &mut [f32],
            ) -> TieBand {
                TieBand::NORMALIZED
            }
        }

        let armed = Arc::new(AtomicBool::new(false));
        let teardown_armed = Arc::new(AtomicBool::new(false));
        let shared = SharedPlugin::new("shared-p", EventSet::of([EventKind::Membership]));
        let mut catalog = StageRegistry::builtin().holding_labels().sending_copies();
        catalog.plugin(&shared).expect("register shared-p");
        let (armed_cb, teardown_cb) = (Arc::clone(&armed), Arc::clone(&teardown_armed));
        catalog
            .scorer("panic-forwards", move || {
                Box::new(PanicsInForwardsTo(
                    Arc::clone(&armed_cb),
                    Arc::clone(&teardown_cb),
                ))
            })
            .expect("register panic-forwards");

        let doc1: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
generation: 1
plugins:
  shared-p: {}
profiles:
  gone:
    score: [shared-p, panic-forwards]
    pick: best
  stay:
    pick: random
bindings:
  - match: { model: \"gone-*\" }
    profile: gone
  - match: { model: \"*\" }
    profile: stay
",
        )
        .expect("parse gen 1");
        let doc2: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
generation: 2
profiles:
  stay:
    pick: random
bindings:
  - match: { model: \"*\" }
    profile: stay
",
        )
        .expect("parse gen 2");
        let copy_doc: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
plugins:
  shared-p: {}
profiles:
  shadow-p:
    score: [shared-p]
    pick: best
bindings:
  - match: { model: \"*\" }
    profile: shadow-p
",
        )
        .expect("parse copy");

        let store = MemoryStore::new();
        let spec1 = AppliedSpec::validate_in(&doc1, &catalog, &[]).expect("valid gen 1");
        store.apply(spec1).expect("apply gen 1");
        let old = store.snapshot();
        let copy = old.spec().copies_validator()(&copy_doc, &catalog, &[]).expect("copy");
        assert!(!copy.engine().hears().contains(EventKind::Membership));

        let spec2 = AppliedSpec::validate_in(&doc2, &catalog, &[]).expect("valid gen 2");
        armed.store(true, Ordering::Release);
        store
            .apply(spec2)
            .expect("removing profile with panicking lifecycle must publish cleanly");
        assert_eq!(store.snapshot().spec().generation(), 2);
        assert!(
            copy.engine().hears().contains(EventKind::Membership),
            "removed profile claim must retire without invoking stage callbacks"
        );
        copy.engine()
            .on_membership(&Membership::Added(WorkerId(99)));
        assert_eq!(shared.counts(), (1, 1, 0));
        drop(old);

        armed.store(false, Ordering::Release);
        let spec_drop = AppliedSpec::validate_in(&doc1, &catalog, &[]).expect("valid drop gen");
        let engine_drop = InProcess::new(spec_drop);
        let copy_drop =
            engine_drop.spec().copies_validator()(&copy_doc, &catalog, &[]).expect("copy drop");
        assert!(!copy_drop.engine().hears().contains(EventKind::Membership));
        let _ = engine_drop.limits_rates();
        armed.store(true, Ordering::Release);
        teardown_armed.store(true, Ordering::Release);
        drop(engine_drop);
        assert!(copy_drop.engine().hears().contains(EventKind::Membership));
        copy_drop
            .engine()
            .on_membership(&Membership::Added(WorkerId(100)));
        assert_eq!(shared.counts(), (1, 2, 0));

        armed.store(false, Ordering::Release);
        teardown_armed.store(false, Ordering::Release);
        let spec_retire = AppliedSpec::validate_in(&doc1, &catalog, &[]).expect("valid retire gen");
        let engine_retire = InProcess::new(spec_retire);
        let copy_retire =
            engine_retire.spec().copies_validator()(&copy_doc, &catalog, &[]).expect("copy retire");
        assert!(!copy_retire.engine().hears().contains(EventKind::Membership));
        armed.store(true, Ordering::Release);
        teardown_armed.store(true, Ordering::Release);
        engine_retire.retire();
        assert!(copy_retire.engine().hears().contains(EventKind::Membership));
        copy_retire
            .engine()
            .on_membership(&Membership::Added(WorkerId(101)));
        assert_eq!(shared.counts(), (1, 3, 0));
    }

    #[test]
    fn standalone_shadow_engine_joining_live_spec_replaces_live_claim_with_copy_claim() {
        let shared = SharedPlugin::new("shared-p", EventSet::of([EventKind::Membership]));
        let mut catalog = StageRegistry::builtin().holding_labels().sending_copies();
        catalog.plugin(&shared).expect("register shared-p");

        let make_doc = |generation: u64| -> PolicySpec {
            let mut doc: PolicySpec = serde_yaml::from_str(
                "\
apiVersion: smg.policy/v1
plugins:
  shared-p: {}
profiles:
  shadowed:
    score: [shared-p]
    pick: best
bindings:
  - match: { model: \"*\" }
    profile: shadowed
    shadow: { percent: 100 }
",
            )
            .expect("parse policy");
            doc.generation = generation;
            doc
        };

        let doc1 = make_doc(1);
        let doc2 = make_doc(2);
        let live_spec = AppliedSpec::validate_in(&doc1, &catalog, &[]).expect("live gen 1");
        let live_engine = InProcess::new(live_spec);
        let copy_gen1 =
            AppliedSpec::validate_in(&doc1.for_copies().expect("copies 1"), &catalog, &[])
                .expect("standalone copy gen 1");
        let shadow_engine = InProcess::new(copy_gen1);

        let copy_gen2 = live_engine.spec().copies_validator()(
            &doc2.for_copies().expect("copies 2"),
            &catalog,
            &[],
        )
        .expect("copy gen 2");
        shadow_engine.apply(copy_gen2).expect("apply copy gen 2");

        assert!(
            !shadow_engine
                .spec()
                .engine()
                .hears()
                .contains(EventKind::Membership),
            "shadow engine joining a live spec must replace its standalone live claim with a copy claim"
        );
        let added_before = shared.counts().1;
        live_engine.joined("http://w1:8000");
        shadow_engine.joined("http://w1:8000");
        assert_eq!(
            shared.counts().1 - added_before,
            1,
            "joining live spec must deduplicate membership notifications across both engines"
        );

        drop(live_engine);
        assert!(shadow_engine
            .spec()
            .engine()
            .hears()
            .contains(EventKind::Membership));
        shadow_engine.joined("http://w2:8000");
        assert_eq!(shared.counts().1 - added_before, 2);
    }

    #[test]
    fn discarded_incoming_copy_profile_clone_cannot_silence_later_rebuilt_generation() {
        let shadow_only = SharedPlugin::new("shadow-b", EventSet::of([EventKind::Membership]));
        let mut catalog = StageRegistry::builtin().holding_labels().sending_copies();
        catalog.plugin(&shadow_only).expect("register shadow-b");

        let plain_live_doc: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
profiles:
  p: { pick: random }
bindings:
  - match: { model: \"*\" }
    profile: p
",
        )
        .expect("parse plain live");
        let make_copy = |generation: u64, weight: f32| -> PolicySpec {
            let mut doc: PolicySpec = serde_yaml::from_str(&format!(
                "\
apiVersion: smg.policy/v1
plugins:
  shadow-b: {{}}
profiles:
  shadow-p:
    score:
      - shadow-b: {{ weight: {weight} }}
    pick: best
bindings:
  - match: {{ model: \"*\" }}
    profile: shadow-p
"
            ))
            .expect("parse copy");
            doc.generation = generation;
            doc
        };

        let live_spec =
            AppliedSpec::validate_in(&plain_live_doc, &catalog, &[]).expect("valid live");
        let validate = live_spec.copies_validator();
        let gen1 = validate(&make_copy(1, 1.0), &catalog, &[]).expect("gen 1");
        let copy_engine = InProcess::new(gen1);

        let gen2 = validate(&make_copy(2, 1.0), &catalog, &[]).expect("gen 2");
        let retained_gen2 = Arc::clone(&gen2.engine().profiles()[0]);
        copy_engine.apply(gen2).expect("apply unchanged gen 2");

        let gen3 = validate(&make_copy(3, 2.0), &catalog, &[]).expect("gen 3");
        copy_engine.apply(gen3).expect("apply rebuilt gen 3");

        assert!(
            copy_engine
                .spec()
                .engine()
                .hears()
                .contains(EventKind::Membership),
            "retained clone of discarded incoming gen 2 profile must not silence rebuilt gen 3"
        );
        copy_engine.joined("http://w1:8000");
        assert_eq!(shadow_only.counts().1, 1);
        drop(retained_gen2);

        let stale = validate(&make_copy(3, 3.0), &catalog, &[]).expect("stale gen 3");
        let retained_stale = Arc::clone(&stale.engine().profiles()[0]);
        assert!(copy_engine.apply(stale).is_err());

        let gen4 = validate(&make_copy(4, 4.0), &catalog, &[]).expect("gen 4");
        copy_engine.apply(gen4).expect("apply rebuilt gen 4");
        assert!(copy_engine
            .spec()
            .engine()
            .hears()
            .contains(EventKind::Membership));
        copy_engine.joined("http://w2:8000");
        assert_eq!(shadow_only.counts().1, 2);
        drop(retained_stale);
    }
}
