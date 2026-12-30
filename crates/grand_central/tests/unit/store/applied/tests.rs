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
    let shadow_doc = |generation: u64| {
        let mut doc: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  current: { pick: round-robin }
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: current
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
    store.lend_cache_indexes(Arc::new(TaggedIndexes(16)));
    store.lend_copy_cache_indexes(Arc::new(TaggedIndexes(32)));

    // Gen 1 with shadow: copies_world exists at gen 1 with its own engine and copy indexes.
    store.apply(shadow_doc(1)).expect("apply gen 1");
    store.deciding(|world| {
        let copies = world.copies_world().expect("copies world stands");
        assert_eq!(copies.spec().generation(), 1);
        assert_eq!(world.front().affinity().block_size("m"), Some(16));
        assert_eq!(copies.front().affinity().block_size("m"), Some(32));
    });

    // Gen 2 without shadow: copies_world retires to None.
    store.apply(plain_doc(2)).expect("apply gen 2");
    assert!(store.deciding(|world| world.copies_world().is_none()));

    // Gen 3 re-adding shadow: fresh copies_world gets copy_indexes re-attached.
    store.apply(shadow_doc(3)).expect("apply gen 3");
    store.deciding(|world| {
        let copies = world.copies_world().expect("copies world returns");
        assert_eq!(copies.spec().generation(), 3);
        assert_eq!(world.front().affinity().block_size("m"), Some(16));
        assert_eq!(copies.front().affinity().block_size("m"), Some(32));
    });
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
    assert!(copies_events >= 1, "copies engine should have faulted");
    let during = store.stats().engine_faults;
    assert_eq!(
        during.events, 0,
        "copies faults must stay off live store totals"
    );

    store.apply(plain_doc(2)).expect("remove shadow gen 2");
    let after = store.stats().engine_faults;
    assert!(after.decisions >= during.decisions);
    assert!(after.events >= during.events);
    assert!(after.upkeep >= during.upkeep);
}

#[cfg(feature = "controller")]
#[test]
fn a_controller_refuses_a_keeps_loads_stage_beside_a_shadow() {
    use crate::{
        document::{spec::Needs, SpecError},
        engine::{
            framework::{Scorer, TieBand},
            view::{Candidate, RequestFacts},
        },
        stages::Lifecycle,
    };

    #[derive(Debug)]
    struct LoadKeeper;

    impl Lifecycle for LoadKeeper {
        fn keeps_loads(&self) -> bool {
            true
        }
    }

    impl Scorer for LoadKeeper {
        fn name(&self) -> &'static str {
            "load-keeper"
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
        .scorer("load-keeper", || Box::new(LoadKeeper))
        .expect("free scorer name");

    let refused: PolicySpec = serde_yaml::from_str(
        "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  keeping:
    score: [load-keeper]
    pick: best
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: keeping
    shadow: { labels: [lane=trial], percent: 100 }
",
    )
    .expect("refused spec");
    let err = AppliedSpec::validate_in(&refused, &catalog, &[])
        .expect_err("keeps_loads stage on a shadow binding is refused on a controller");
    assert!(
        matches!(
            err,
            SpecError::NotInBuild { ref path, what }
                if path == "bindings[0].shadow" && what.contains("worker load reports")
        ),
        "unexpected error: {err:?}"
    );

    // A keeps_loads stage on a non-shadow binding beside a round-robin shadow binding is allowed.
    let beside: PolicySpec = serde_yaml::from_str(
        "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  keeping:
    score: [load-keeper]
    pick: best
  plain: { pick: round-robin }
bindings:
  - match: { model: \"plain-model\" }
    labels: [lane=live]
    profile: keeping
  - match: { model: \"shadow-model\" }
    labels: [lane=live]
    profile: plain
    shadow: { labels: [lane=trial], percent: 100 }
",
    )
    .expect("beside spec");
    AppliedSpec::validate_in(&beside, &catalog, &[])
        .expect("keeps_loads stage on a non-shadow binding remains allowed");
}

#[cfg(feature = "controller")]
impl super::Applied {
    pub(crate) fn keeper_revisions(&self) -> (usize, usize) {
        self.engine.keeper_revisions()
    }
}
