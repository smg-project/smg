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
