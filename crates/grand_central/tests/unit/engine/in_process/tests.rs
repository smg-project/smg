use std::{cell::Cell, collections::BTreeSet};

use openai_protocol::worker::WorkerStatus;
use smg_worker::{
    identity::builder::BasicWorkerBuilder,
    runtime::StallReason,
    test_support::{no_health_check, ready_worker},
    worker::WorkerSpec,
};

use super::*;
use crate::{
    document::spec::{BindingSpec, Needs, PolicySpec},
    engine::{
        decision::Targets,
        framework::{InTheWay, TieBand},
        in_process::{lists::PublishedList, request::PlaceRequest},
        view::RequestFacts,
    },
    policies::random::Random,
    stages::{registry::StageRegistry, Lifecycle},
};

impl InProcess {
    pub(super) fn values_made(&self) -> u64 {
        self.epochs.load(Ordering::Relaxed)
    }
}

thread_local! {
    static KEEPING_ADMITTED: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    static AFTER_SAY_LOAD: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

pub(super) fn lookups() -> u32 {
    booked::tests::lookups()
}

pub(super) fn run_keeping_admitted() {
    if let Some(step) = KEEPING_ADMITTED.with(RefCell::take) {
        step();
    }
}

pub(super) fn keeping_admitted(step: impl FnOnce() + 'static) {
    KEEPING_ADMITTED.with(|kept| *kept.borrow_mut() = Some(Box::new(step)));
}

pub(super) fn run_after_say_load() {
    if let Some(step) = AFTER_SAY_LOAD.with(RefCell::take) {
        step();
    }
}

pub(in crate::engine::in_process) fn after_say_load(step: impl FnOnce() + 'static) {
    AFTER_SAY_LOAD.with(|kept| *kept.borrow_mut() = Some(Box::new(step)));
}

const MODEL: &str = "model-a";

fn engine_of(document: &PolicySpec) -> InProcess {
    InProcess::new(AppliedSpec::validate(document).expect("the document validates"))
}

fn preset(name: &str) -> InProcess {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = 1;
    engine_of(&document)
}

fn pool(workers: usize) -> Arc<[Arc<dyn Worker>]> {
    (0..workers)
        .map(|at| ready_worker(&format!("http://worker-{at}:8000"), MODEL))
        .collect()
}

fn alone(engine: &InProcess) -> AloneProfile {
    match engine.spec().place_for(MODEL, Phase::Single) {
        Place::Alone(profile) => profile,
        other => panic!("not picked alone: {other:?}"),
    }
}

fn round_robin_with(filter: &str) -> InProcess {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    let profile = document
        .profiles
        .get_mut("round_robin")
        .expect("the preset's profile");
    profile.filter.push(filter.into());
    engine_of(&document)
}

#[test]
fn a_lists_records_take_the_image_bit_its_host_says() {
    let engine = preset("round_robin");
    let (list, asked) = (pool(4), Cell::new(0));
    let spec = engine.standing_spec();
    let members = engine.pool_members_with_fixed_facts(spec, &list, |worker| {
        asked.set(asked.get() + 1);
        FixedFacts {
            vision: Arc::ptr_eq(worker, &list[1]),
            ..FixedFacts::default()
        }
    });
    assert_eq!(asked.get(), 4, "asked at the call, once a worker");
    let sees = |members: &PoolMembers| {
        let fixed = members
            .records(engine.standing_spec(), &engine.clock)
            .fixed();
        fixed.iter().map(|row| row.vision).collect::<Vec<_>>()
    };
    assert_eq!(sees(&members), [false, true, false, false]);
    assert_eq!(asked.get(), 4, "and not again where the records are read");
    assert_eq!(sees(&engine.pool_members(&list)), [false; 4]);
}

#[test]
fn the_members_hold_the_shared_list() {
    let engine = preset("round_robin");
    let list = pool(5);
    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = engine.pool_members(&list);
    assert!(Arc::ptr_eq(members.workers(), &list));
    let again = engine.pool_members(&list);
    assert!(Arc::ptr_eq(again.workers(), &list));
    assert_ne!(
        members.rotation.0.load(Ordering::Relaxed),
        again.rotation.0.load(Ordering::Relaxed),
        "each pool made draws the place its turns start at"
    );
}

#[test]
fn a_place_is_found_by_its_model_and_phase() {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    let profile = document
        .profiles
        .remove("round_robin")
        .expect("the preset's profile");
    document.profiles.insert("anything".to_string(), profile);
    document.bindings[0].profile = Some("anything".into());
    document.bindings[0].matcher.model = "served-*".to_string();
    let engine = engine_of(&document);
    assert!(matches!(
        engine.spec().place_for("served-a", Phase::Single),
        Place::Alone(_)
    ));
    assert_eq!(
        engine.spec().place_for("other", Phase::Single),
        Place::Unbound
    );
    assert_eq!(engine.spec().place_for("", Phase::Single), Place::Unbound);
    let every = preset("round_robin");
    assert_eq!(
        every.spec().place_for("", Phase::Single),
        every.spec().place_for(MODEL, Phase::Single)
    );
    assert!(matches!(
        every.spec().place_for("", Phase::Single),
        Place::Alone(_)
    ));
}

#[test]
fn a_place_is_picked_alone_where_its_picker_decides_by_itself() {
    for name in ["round_robin", "random", "passthrough", "bucket"] {
        let engine = preset(name);
        let document = engine.spec();
        let place = document.place_for(MODEL, Phase::Single);
        assert!(matches!(place, Place::Alone(_)), "{name}: {place:?}");
    }
    for name in [
        "power_of_two",
        "least_load",
        "consistent_hashing",
        "prefix_hash",
        "manual",
        "cache_aware",
    ] {
        let engine = preset(name);
        let document = engine.spec();
        let Place::NotAlone {
            profile,
            in_the_way: stage,
        } = document.place_for(MODEL, Phase::Single)
        else {
            panic!("{name} is picked alone");
        };
        assert_eq!(profile, name);
        assert!(!stage.to_string().is_empty(), "{name}: {stage}");
    }
    assert_eq!(
        preset("manual").spec().place_for(MODEL, Phase::Single),
        Place::NotAlone {
            profile: "manual",
            in_the_way: InTheWay::Picker("manual"),
        }
    );
    assert!(matches!(
        preset("least_load").spec().place_for(MODEL, Phase::Single),
        Place::NotAlone {
            in_the_way: InTheWay::Scorer(_),
            ..
        }
    ));
}

#[test]
fn a_pairs_side_is_picked_alone_at_its_own_place_only() {
    let mut document =
        PolicySpec::pair_presets("round_robin", "round_robin").expect("built-in presets");
    document.generation = 1;
    let engine = engine_of(&document);
    assert!(matches!(
        engine.spec().place_for(MODEL, Phase::Prefill),
        Place::Alone(_)
    ));
    assert!(matches!(
        engine.spec().place_for(MODEL, Phase::Decode),
        Place::Alone(_)
    ));
    assert_eq!(
        engine.spec().place_for(MODEL, Phase::Single),
        Place::Unbound
    );
    assert_eq!(
        engine.spec().place_for(MODEL, Phase::Encode),
        Place::Unbound
    );

    for (filter, own) in [
        ("has-capacity", Phase::Prefill),
        ("has-room", Phase::Decode),
    ] {
        let engine = round_robin_with(filter);
        for phase in [Phase::Single, Phase::Prefill, Phase::Decode, Phase::Encode] {
            let document = engine.spec();
            let place = document.place_for(MODEL, phase);
            if phase == own {
                assert!(matches!(place, Place::Alone(_)), "{filter} at {phase:?}");
            } else {
                let stage = InTheWay::Filter(filter);
                let profile = "round_robin";
                let named = Place::NotAlone {
                    profile,
                    in_the_way: stage,
                };
                assert_eq!(place, named, "{phase:?}");
            }
        }
    }
}

#[test]
fn a_document_is_decided_whole_where_each_place_is_picked_alone_or_fed() {
    let whole = |engine: &InProcess, fed: Needs| engine.spec().engine().single_and_fed(fed);
    let nothing = Needs::default();
    for name in ["round_robin", "random", "passthrough"] {
        assert!(whole(&preset(name), nothing), "{name}");
    }
    for name in ["power_of_two", "least_load", "bucket"] {
        let engine = preset(name);
        let declared = engine.spec().engine().needs_for(MODEL, Phase::Single);
        assert!(!declared.affinity && !declared.ring, "{name}");
        assert!(whole(&engine, declared), "{name}");
    }
    assert!(
        !whole(&preset("least_load"), nothing),
        "its scorer reads reports"
    );
    let default = preset("cache_aware");
    let declared = default.spec().engine().needs_for(MODEL, Phase::Single);
    assert!(declared.affinity && declared.loads && declared.sent_prefixes);
    assert!(whole(&default, declared));
    assert!(!whole(&default, nothing));
    let unfed = Needs {
        loads: false,
        ..declared
    };
    assert!(!whole(&default, unfed), "its load stages read reports");
    for name in ["consistent_hashing", "prefix_hash", "manual"] {
        assert!(!whole(&preset(name), declared), "{name}");
    }
    let mut pair =
        PolicySpec::pair_presets("round_robin", "round_robin").expect("built-in presets");
    pair.generation = 1;
    assert!(!whole(&engine_of(&pair), declared));
}

#[test]
fn a_profile_without_a_health_test_is_not_picked_alone() {
    for (at, left_out) in [(0, "healthy"), (1, "not-overloaded")] {
        let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
        let profile = document
            .profiles
            .get_mut("round_robin")
            .expect("the preset's profile");
        assert_eq!(profile.filter[at].name(), left_out);
        profile.filter.remove(at);
        let stage = InTheWay::NoFilter(left_out);
        let profile = "round_robin";
        assert_eq!(
            engine_of(&document).spec().place_for(MODEL, Phase::Single),
            Place::NotAlone {
                profile,
                in_the_way: stage
            }
        );
    }
}

#[test]
fn a_pick_turns_the_pools_own_rotation() {
    for workers in [1, 2, 3, 8, 16, 64] {
        let engine = preset("round_robin");
        let profile = alone(&engine);
        let members = PublishedList::new(pool(workers));
        let first = engine
            .pick(
                &engine.spec(),
                profile,
                members.lent(),
                RoutingState::eligible,
            )
            .expect("a worker");
        for step in 1..2 * workers {
            let at = engine.pick(
                &engine.spec(),
                profile,
                members.lent(),
                RoutingState::eligible,
            );
            assert_eq!(at, Some((first + step) % workers), "{workers} workers");
        }
    }
}

#[test]
fn a_pick_that_keeps_nobody_keeps_its_turn() {
    let engine = preset("round_robin");
    let profile = alone(&engine);
    let members = PublishedList::new(pool(4));
    let pick = |admits: fn(RoutingState) -> bool| {
        engine.pick(&engine.spec(), profile, members.lent(), admits)
    };
    let first = pick(RoutingState::eligible).expect("a worker");
    let word = &engine.members_of(members.lent()).rotation.0;
    let before = word.load(Ordering::Relaxed);
    assert_eq!(pick(|_| false), None, "no worker passes");
    let turns = word.load(Ordering::Relaxed) - before;
    assert_eq!(turns, 1, "the turn of the pick, and no other");
    assert_eq!(pick(RoutingState::eligible), Some((first + 2) % 4));
}

#[test]
fn a_random_pick_is_one_draw_over_the_ready_workers() {
    let engine = preset("random");
    let document = engine.spec();
    let profile = alone(&engine);
    let list = pool(8);
    list[3].set_status(WorkerStatus::NotReady);
    let members = PublishedList::new(Arc::clone(&list));
    let (mut picks, mut passes) = ([0u32; 8], [0u32; 8]);
    for _ in 0..4_000 {
        let at = engine.pick(&document, profile, members.lent(), RoutingState::eligible);
        picks[at.expect("a ready worker")] += 1;
        let at = engine.pick_among(&document, profile, &list, RoutingState::eligible);
        passes[at.expect("a ready worker")] += 1;
    }
    for shares in [picks, passes] {
        assert_eq!(shares[3], 0, "{shares:?}");
        let even = |&share: &u32| (350..800).contains(&share);
        assert_eq!(
            shares.iter().filter(|share| even(share)).count(),
            7,
            "{shares:?}"
        );
    }

    // With one ready worker in 64, eight draws miss nearly nine times in ten and force a pass.
    let wide = pool(64);
    for worker in wide.iter().skip(1) {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(wide);
    for _ in 0..200 {
        let at = engine.pick(&document, profile, members.lent(), RoutingState::eligible);
        assert_eq!(at, Some(0));
    }
}

#[test]
fn a_pick_runs_under_the_handle_its_profile_was_asked_of() {
    let engine = preset("round_robin");
    let handle = engine.spec();
    let profile = alone(&engine);
    let mut next = PolicySpec::preset("random").expect("a built-in preset");
    next.generation = 2;
    let next = AppliedSpec::validate(&next).expect("the document validates");
    engine.apply(next).expect("a number above the standing one");

    let members = PublishedList::new(pool(8));
    let pick = || engine.pick(&handle, profile, members.lent(), RoutingState::eligible);
    let first = pick().expect("a worker");
    for step in 1..16 {
        assert_eq!(pick(), Some((first + step) % 8), "the handle's rotation");
    }
}

#[test]
fn a_pick_under_a_document_with_no_profile_at_its_position_names_no_worker() {
    let mut wide = PolicySpec::preset("round_robin").expect("a built-in preset");
    let spare = wide.profiles["round_robin"].clone();
    wide.profiles.insert("a_spare".to_owned(), spare);
    let wide = engine_of(&wide);
    // `a_spare` sorts first, putting the bound profile beyond the smaller spec's last slot.
    let profile = alone(&wide);
    assert_eq!(profile, AloneProfile(1));
    let list = pool(4);
    let own = wide.pick_among(&wide.spec(), profile, &list, RoutingState::eligible);
    assert!(own.is_some(), "its own document picks");

    let engine = preset("round_robin");
    let handle = engine.spec();
    let members = PublishedList::new(Arc::clone(&list));
    let turn = engine.pick(&handle, profile, members.lent(), RoutingState::eligible);
    assert_eq!(turn, None);
    let pass = engine.pick_among(&handle, profile, &list, RoutingState::eligible);
    assert_eq!(pass, None);
}

#[test]
fn each_pool_turns_its_own_word() {
    let engine = preset("round_robin");
    let profile = alone(&engine);
    let (one, other) = (pool(5), pool(5));
    let (one, other) = (
        PublishedList::new(Arc::clone(&one)),
        PublishedList::new(Arc::clone(&other)),
    );
    let first = engine
        .pick(&engine.spec(), profile, one.lent(), RoutingState::eligible)
        .expect("a worker");
    let apart = engine
        .pick(
            &engine.spec(),
            profile,
            other.lent(),
            RoutingState::eligible,
        )
        .expect("a worker");
    for step in 1..=10 {
        assert_eq!(
            engine.pick(&engine.spec(), profile, one.lent(), RoutingState::eligible),
            Some((first + step) % 5)
        );
        assert_eq!(
            engine.pick(
                &engine.spec(),
                profile,
                other.lent(),
                RoutingState::eligible
            ),
            Some((apart + step) % 5)
        );
    }
}

#[test]
fn a_pick_keeps_exact_shares_past_workers_not_ready() {
    let engine = preset("round_robin");
    let profile = alone(&engine);
    let shares = |members: &PublishedList, picks: usize| {
        let mut times = vec![0usize; members.workers().len()];
        for _ in 0..picks {
            times[engine
                .pick(
                    &engine.spec(),
                    profile,
                    members.lent(),
                    RoutingState::eligible,
                )
                .expect("a worker")] += 1;
        }
        times
    };
    let leave = |list: &[Arc<dyn Worker>], ready: &dyn Fn(usize) -> bool| {
        for (at, worker) in list.iter().enumerate() {
            if !ready(at) {
                worker.set_status(WorkerStatus::NotReady);
            }
        }
    };

    let list = pool(8);
    leave(&list, &|at| at != 5);
    let members = PublishedList::new(Arc::clone(&list));
    let times = shares(&members, 8 * 7 * 3);
    for (at, &times) in times.iter().enumerate() {
        assert_eq!(times, if at == 5 { 0 } else { 24 }, "worker {at} of 8");
    }

    // Three cycles give 48 misses, exactly one rotation through the 48 ready workers.
    let list = pool(64);
    leave(&list, &|at| at % 4 != 1);
    let members = PublishedList::new(Arc::clone(&list));
    let times = shares(&members, 64 * 3);
    for (at, &times) in times.iter().enumerate() {
        assert_eq!(times, if at % 4 == 1 { 0 } else { 4 }, "worker {at} of 64");
    }

    // Start on the gap to expose any bias toward its immediate successor.
    let list = pool(64);
    leave(&list, &|at| !(20..36).contains(&at));
    let members = PublishedList::new(Arc::clone(&list));
    let made = engine.members_of(members.lent());
    made.rotation.0.store(20, Ordering::Relaxed);
    let times = shares(&members, 64 * 3);
    for (at, &times) in times.iter().enumerate() {
        let expected = if (20..36).contains(&at) { 0 } else { 4 };
        assert_eq!(times, expected, "worker {at} of 64, a run not ready");
    }
}

#[test]
fn a_pick_tests_a_worker_as_the_worker_tests_itself() {
    let engine = preset("round_robin");
    let profile = alone(&engine);
    let list = pool(4);
    list[0].set_status(WorkerStatus::NotReady);
    list[1].set_overloaded(true);
    list[2].set_stall(Some(StallReason::Wedged));
    let members = PublishedList::new(Arc::clone(&list));
    for _ in 0..8 {
        assert_eq!(
            engine.pick(
                &engine.spec(),
                profile,
                members.lent(),
                RoutingState::eligible
            ),
            Some(3)
        );
    }
    let lifted: BTreeSet<usize> = (0..8)
        .filter_map(|_| {
            engine.pick(
                &engine.spec(),
                profile,
                members.lent(),
                RoutingState::eligible_ignoring_overload,
            )
        })
        .collect();
    assert_eq!(lifted, BTreeSet::from([1, 3]));

    list[3].set_overloaded(true);
    assert_eq!(
        engine.pick(
            &engine.spec(),
            profile,
            members.lent(),
            RoutingState::eligible
        ),
        None
    );
    assert_eq!(
        engine.pick_among(&engine.spec(), profile, &list, RoutingState::eligible),
        None
    );
    assert!(engine
        .pick(
            &engine.spec(),
            profile,
            members.lent(),
            RoutingState::eligible_ignoring_overload
        )
        .is_some());
    let empty = PublishedList::new(pool(0));
    assert_eq!(
        engine.pick(
            &engine.spec(),
            profile,
            empty.lent(),
            RoutingState::eligible
        ),
        None
    );
    assert_eq!(
        engine.pick_among(&engine.spec(), profile, &[], RoutingState::eligible),
        None
    );
}

#[test]
fn a_pick_that_asked_every_worker_is_not_followed_by_a_pass() {
    for workers in [1, 2, 8, 64] {
        let list = pool(workers);
        for worker in list.iter() {
            worker.set_overloaded(true);
        }
        let reads_under = |name: &str| {
            let engine = preset(name);
            let members = PublishedList::new(Arc::clone(&list));
            let reads = Cell::new(0);
            let counted = |state: RoutingState| {
                reads.set(reads.get() + 1);
                state.eligible()
            };
            assert_eq!(
                engine.pick(&engine.spec(), alone(&engine), members.lent(), counted),
                None
            );
            reads.get()
        };
        assert_eq!(reads_under("passthrough"), workers, "each worker once");
        assert!(reads_under("round_robin") > workers, "turns, then a pass");
    }
}

#[test]
fn a_pick_among_a_list_turns_the_rotation_of_the_workers_that_pass() {
    let engine = preset("round_robin");
    let profile = alone(&engine);
    let list = pool(9);
    let part: Vec<Arc<dyn Worker>> = (0..9)
        .filter(|at| at % 3 != 0)
        .map(|at| Arc::clone(&list[at]))
        .collect();
    part[2].set_status(WorkerStatus::NotReady);
    let mut times = [0usize; 6];
    for _ in 0..5 * 7 {
        times[engine
            .pick_among(&engine.spec(), profile, &part, RoutingState::eligible)
            .expect("a worker")] += 1;
    }
    assert_eq!(times, [7, 7, 0, 7, 7, 7]);
}

#[derive(Debug, Default)]
struct Names {
    passes: Mutex<Vec<u64>>,
    decisions: Mutex<Vec<u64>>,
}

impl Names {
    fn one(heard: &Mutex<Vec<u64>>) -> u64 {
        let mut heard = heard.lock();
        assert_eq!(heard.len(), 1, "one set was named");
        heard.pop().expect("a word")
    }
}

#[derive(Debug)]
struct NamesSets(Arc<Names>);

impl Lifecycle for NamesSets {}

impl Picker for NamesSets {
    fn name(&self) -> &'static str {
        "names-sets"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        let key = RoundRobin::set_key(candidates, kept);
        self.0.decisions.lock().push(key);
        Random.pick(facts, candidates, kept, scores, band, out);
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn picks_alone(&self) -> bool {
        true
    }

    fn pick_among(&self, set: u64, _: usize) -> usize {
        self.0.passes.lock().push(set);
        0
    }
}

fn naming_sets() -> (InProcess, Arc<Names>) {
    let names = Arc::new(Names::default());
    let kept = Arc::clone(&names);
    let mut stages = StageRegistry::builtin();
    let make = move || -> Box<dyn Picker> { Box::new(NamesSets(Arc::clone(&kept))) };
    stages.picker("names-sets", make).expect("a free name");
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.generation = 1;
    let profile = document.profiles.get_mut("round_robin");
    profile.expect("the preset's profile").pick = "names-sets".into();
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = InProcess::new(spec.expect("the stages hold the picker"));
    (engine, names)
}

fn named_on_both_roads(engine: &InProcess, names: &Names, members: &PublishedList) -> (u64, u64) {
    use super::single::tests::{request, Asks};

    let gone = [WorkerId(7)];
    let handle = engine.spec();
    let at = engine.pick(
        &handle,
        alone(engine),
        members.lent(),
        RoutingState::eligible,
    );
    assert!(at.is_some(), "a worker passes");
    let pass = Names::one(&names.passes);
    let mut retry = request();
    retry.facts.attempt = 1;
    retry.facts.tried = &gone;
    let asks = Asks::of(retry, Some(members));
    let decided = engine.decide_at(&asks, Instant::now);
    let (outcome, _) = decided
        .expect("a decision")
        .whole()
        .expect("a retry is decided whole");
    assert!(outcome.decision.pick().is_some(), "a pick");
    (pass, Names::one(&names.decisions))
}

#[test]
fn a_pass_names_a_set_as_a_whole_decision_names_the_rows_it_kept() {
    let (engine, names) = naming_sets();
    let list = pool(3);
    list[1].set_status(WorkerStatus::NotReady);
    let plain = PublishedList::new(Arc::clone(&list));
    let (pass, decision) = named_on_both_roads(&engine, &names, &plain);
    assert_eq!(pass, decision, "nothing stated");
    let mut next = 1000;
    let stated = PublishedList::with_facts(Arc::clone(&list), |_| {
        next += 1;
        FixedFacts {
            id: Some(WorkerId(next)),
            ..FixedFacts::default()
        }
    });
    let (own_pass, own_decision) = named_on_both_roads(&engine, &names, &stated);
    assert_eq!(own_pass, own_decision, "ids the program states");
    assert_ne!(own_pass, pass, "the stated ids name the set");
}

#[test]
fn a_pass_names_a_rank_of_an_engine_as_a_whole_decision_names_its_row() {
    let (engine, names) = naming_sets();
    let rank = |rank: usize| -> Arc<dyn Worker> {
        let built = <BasicWorkerBuilder>::from_spec(WorkerSpec::new("grpc://engine:9000"));
        let built = built.dp_config(rank, 2).health_config(no_health_check());
        let worker = built.build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };
    let alone = Arc::clone(&pool(1)[0]);
    let list: Arc<[Arc<dyn Worker>]> = [rank(0), rank(1), alone].into();
    let members = PublishedList::new(Arc::clone(&list));
    let named_less = |at: usize| {
        list[at].set_status(WorkerStatus::NotReady);
        let (pass, decision) = named_on_both_roads(&engine, &names, &members);
        list[at].set_status(WorkerStatus::Ready);
        assert_eq!(pass, decision, "less the rank {at}");
        pass
    };
    assert_ne!(named_less(0), named_less(1), "the rank is in the name");
}

#[test]
fn a_callers_own_list_keeps_a_rotation_of_its_own() {
    let (engine, names) = naming_sets();
    let profile = alone(&engine);
    let handle = engine.spec();
    let own = |list: &[Arc<dyn Worker>]| {
        let at = engine.pick_among(&handle, profile, list, RoutingState::eligible);
        assert_eq!(at, Some(0), "the first that passes");
        Names::one(&names.passes)
    };
    let lent = |list: &Arc<[Arc<dyn Worker>]>| {
        let members = PublishedList::new(Arc::clone(list));
        let at = engine.pick(&handle, profile, members.lent(), RoutingState::eligible);
        assert_eq!(at, Some(0), "the first that passes");
        Names::one(&names.passes)
    };
    let (first, again) = (pool(3), pool(3));
    let word = own(&first);
    assert_eq!(own(&first), word, "one list, one word");
    assert_ne!(lent(&first), word, "a rotation of its own");
    assert_ne!(own(&again), word, "other handles");
    assert_eq!(lent(&again), lent(&first), "the same rows");
}

#[test]
fn a_list_made_with_no_records_is_not_passed_over() {
    let (engine, names) = naming_sets();
    let profile = alone(&engine);
    let list = pool(3);
    list[1].set_status(WorkerStatus::NotReady);
    let bare = engine.pool_members(&list);
    let own = engine.loaded();
    let pick = || own.pick_over(profile, &bare, RoutingState::eligible);
    assert_eq!(pick(), None, "no records: nobody is kept");
    assert!(names.passes.lock().is_empty(), "and no set is named");
    let rows = bare.records(&own.document.spec, &own.clock).fixed();
    assert_eq!(pick(), Some(0), "the first that passes");
    let word = Names::one(&names.passes);
    assert_eq!(word, RoundRobin::set_key(rows, &[0, 2]));
}

#[test]
fn a_request_is_made_from_the_document_its_decision_is_made_under() {
    use super::single::tests::{request, Asks};

    struct ReadsDocument<'a> {
        asks: Asks<'a>,
        expected: &'a AppliedSpec,
        generation: Cell<Option<u64>>,
    }

    impl RequestMaker for ReadsDocument<'_> {
        fn model(&self) -> &str {
            self.asks.model()
        }

        fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
            assert!(
                ptr::eq(spec, self.expected),
                "the maker receives the engine's own document"
            );
            self.generation.set(Some(spec.generation()));
            self.asks.make(spec)
        }
    }

    impl LendsLists for ReadsDocument<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            self.asks.workers()
        }
    }

    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    document.generation = 17;
    let engine = engine_of(&document);
    let members = PublishedList::new(pool(3));
    let maker = ReadsDocument {
        asks: Asks::of(request(), Some(&members)),
        expected: engine.standing_spec(),
        generation: Cell::new(None),
    };

    let (outcome, _) = engine
        .decide_at(&maker, Instant::now)
        .expect("a decision")
        .whole()
        .expect("a whole decision");
    let pick = outcome.decision.pick().expect("a pick");
    let generation = maker.generation.get().expect("the maker ran");
    assert_eq!(generation, document.generation);
    assert_eq!(pick.trace.generation, generation);
}

fn two_model_engine(first: &str, second: &str) -> &'static InProcess {
    let mut doc = PolicySpec::preset("round_robin").expect("round_robin preset");
    let pass = PolicySpec::preset("passthrough").expect("passthrough preset");
    doc.profiles
        .insert("second".to_owned(), pass.profiles["passthrough"].clone());
    doc.bindings[0].matcher.model = first.to_owned();
    let mut other = BindingSpec::default();
    other.matcher.model = second.to_owned();
    other.profile = Some("second".into());
    doc.bindings.push(other);
    Box::leak(Box::new(engine_of(&doc)))
}

#[test]
fn another_model_takes_its_own_path_on_the_same_list() {
    let workers = pool(4);
    let pairs = [
        ("a", "b"),
        ("ab", "ac"),
        ("abc", "axc"),
        ("m-04", "m-05"),
        ("model-7", "modxl-7"),
        ("model-08", "modxl-08"),
        ("bench-model", "bench-modex"),
        ("bench-model", "bexch-model"),
        ("model-len-16-aaa", "model-len-16-aab"),
        ("model-len-17-aaaa", "model-len-17-aaab"),
        ("model-len-17-aaaa", "model-lxn-17-aaaa"),
        (
            "meta-llama/Llama-3.1-8B-Instruct",
            "meta-llama/Llama-3.1-8B-Instrucx",
        ),
        (
            "deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
            "deepseek-ai/DeepSeek-R1-Distill-Llama-70X",
        ),
        (
            "a-very-long-model-name-over-sixty-four-bytes-for-fallback-coverage-a",
            "a-very-long-model-name-over-sixty-four-bytes-for-fallback-coverage-b",
        ),
        ("bench-model", "bench-model-2"),
    ];
    for (first, second) in pairs {
        let engine = two_model_engine(first, second);
        let list = PublishedList::new(Arc::clone(&workers));
        let lent = list.lent();
        let req_a = PlaceRequest::of(first, WorkerLists::Single(lent));
        let placed_a = engine.place(&req_a).expect("first model places");
        assert_eq!(placed_a.profile, "round_robin", "{first} vs {second}");

        let req_b = PlaceRequest::of(second, WorkerLists::Single(lent));
        let placed_b = engine.place(&req_b).expect("second model places");
        assert_eq!(placed_b.profile, "second", "{first} vs {second}");
        assert_eq!(
            engine
                .in_force()
                .spec
                .engine()
                .binding_position(second, Phase::Single),
            Some(1)
        );
    }
}
