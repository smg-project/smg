use std::collections::BTreeSet;

use smg_worker::{
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    worker::WorkerLoadResponse,
};
use tokio::task::AbortHandle;

use super::{
    bare::{stated, two_by},
    unleased::counted,
    *,
};
use crate::{
    engine::{
        decision::BINDING,
        decision_engine::DecisionRefused,
        in_process::{document::SingleFirst, single::tests::engines},
    },
    tracking::lease::TransportClass,
    Draw,
};

mod by_request;
mod ruled;

fn stock() -> PolicySpec {
    let mut document = PolicySpec::preset("power_of_two").expect("a built-in preset");
    document.generation = 1;
    document
}

fn first_under(engine: &InProcess) -> SingleFirst {
    engine.in_force().single_first
}

#[derive(Debug)]
struct Beside {
    panics: bool,
}

impl Lifecycle for Beside {}

impl Scorer for Beside {
    fn name(&self) -> &'static str {
        "beside"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        assert!(!self.panics, "this scorer panics");
        out.fill(0.0);
        TieBand::NORMALIZED
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn reads_request(&self) -> bool {
        !self.panics
    }
}

#[derive(Debug)]
struct HostsDraw;

impl Lifecycle for HostsDraw {}

impl Picker for HostsDraw {
    fn name(&self) -> &'static str {
        "hosts-draw"
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        push_drawn(candidates, kept, out);
    }

    fn draws_first(&self) -> bool {
        true
    }

    fn reads_request(&self) -> bool {
        false
    }
}

fn beside(panics: bool) -> InProcess {
    let mut stages = StageRegistry::builtin();
    let added = stages.scorer("beside", move || Box::new(Beside { panics }));
    added.expect("a free name");
    let mut document = stock();
    let profile = document.profiles.get_mut("power_of_two");
    profile
        .expect("the preset's profile")
        .score
        .push("beside".into());
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    InProcess::new(spec.expect("the stages hold the scorer"))
}

#[test]
fn a_document_whose_every_single_place_is_drawn_asks_the_draw_first() {
    assert_eq!(first_under(&engine_of(&stock())), SingleFirst::Drawn);

    for pick in ["best", "random", "round-robin", "passthrough"] {
        let mut other = stock();
        let profile = other.profiles.get_mut("power_of_two");
        profile.expect("the preset's profile").pick = pick.into();
        assert_eq!(
            first_under(&engine_of(&other)),
            SingleFirst::Decision,
            "{pick}: no draw of two rows"
        );
    }

    let mut stages = StageRegistry::builtin();
    let added = stages.picker("hosts-draw", || Box::new(HostsDraw));
    added.expect("a free name");
    let mut hosts = stock();
    let profile = hosts.profiles.get_mut("power_of_two");
    profile.expect("the preset's profile").pick = "hosts-draw".into();
    let spec = AppliedSpec::validate_in(&hosts, &stages, &[]);
    let engine = InProcess::new(spec.expect("the stages hold the picker"));
    assert_eq!(
        first_under(&engine),
        SingleFirst::Decision,
        "a host's picker that draws"
    );

    assert_eq!(
        first_under(&beside(false)),
        SingleFirst::Decision,
        "a stage that reads the request"
    );

    let mut sampled = stock();
    sampled.explain.sample = 1;
    assert_eq!(
        first_under(&engine_of(&sampled)),
        SingleFirst::Decision,
        "a sample kept"
    );

    let mut two = stock();
    let mut other = two.profiles["power_of_two"].clone();
    other.pick = "best".into();
    two.profiles.insert("other".into(), other);
    let mut binding = two.bindings[0].clone();
    "model-b".clone_into(&mut binding.matcher.model);
    binding.profile = Some("other".into());
    two.bindings.insert(0, binding);
    assert_eq!(
        first_under(&engine_of(&two)),
        SingleFirst::Decision,
        "a place of another kind"
    );

    let mut keyed = stock();
    keyed.view.routing_key = Some(RoutingKeySpec {
        sources: vec![KeySourceSpec {
            header: Some("x-conversation".to_owned()),
            ..KeySourceSpec::default()
        }],
        strip_lineage: false,
    });
    assert_eq!(
        first_under(&engine_of(&keyed)),
        SingleFirst::Decision,
        "a source of a routing value"
    );

    let words = [&["least-requests"][..], &["least-load", "least-requests"]]
        .map(|scorers| first_under(&two_by(scorers)));
    assert_eq!(words, [SingleFirst::Decision, SingleFirst::Drawn]);
}

#[test]
fn a_profile_that_leaves_out_a_test_of_health_is_asked_its_decision() {
    let whole = [
        ("power-of-two", SingleFirst::Drawn),
        ("power-of-two-count-first", SingleFirst::Decision),
    ];
    for (pick, first) in whole {
        let mut document = stock();
        let profile = document.profiles.get_mut("power_of_two");
        profile.expect("the preset's profile").pick = pick.into();
        assert_eq!(first_under(&engine_of(&document)), first, "{pick}");
        for left_out in ["healthy", "not-overloaded"] {
            let mut unfiltered = document.clone();
            let profile = unfiltered.profiles.get_mut("power_of_two");
            let filters = &mut profile.expect("the preset's profile").filter;
            filters.retain(|filter| filter.name() != left_out);
            let engine = hosted(engine_of(&unfiltered));
            assert_eq!(
                first_under(engine),
                SingleFirst::Decision,
                "{pick} without {left_out}"
            );
            for tripped in [false, true] {
                let list = pool(8);
                if tripped {
                    trip(&list[5]);
                } else {
                    list[2].set_status(WorkerStatus::NotReady);
                }
                let members = PublishedList::new(Arc::clone(&list));
                for _ in 0..64 {
                    let request = stated(&members, Prompt::NONE);
                    let placement = engine.place(&request).expect("a placement");
                    let worker = placement.worker.as_ref();
                    assert!(ready(worker), "{pick} without {left_out}");
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Away {
    Over,
    NotReady,
    Tripped,
}

const EVERY: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

type Listed = (usize, Away, &'static [usize]);

fn held_over(
    engine: &'static InProcess,
    list: &Arc<[Arc<dyn Worker>]>,
) -> (BTreeSet<usize>, BTreeSet<&'static str>) {
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let members = PublishedList::new(Arc::clone(list));
    let loaded = engine.loaded();
    let own = loaded.members_of(members.lent());
    let word = own.alone(&loaded.document.spec, MODEL);
    let (profile, _) = word.expect("the list's word");
    let request = stated(&members, Prompt::NONE);
    let call = Call::default();
    let made = Made::asked(loaded, &request, &call);
    let plain = made.plain().expect("a plain request");
    let (mut placed, mut emptied) = (BTreeSet::new(), BTreeSet::new());
    for seed in 0..64u64 {
        let now = Instant::now();
        let mut facts = made.bare(plain, seed).facts;
        let target = loaded.place_drawn(own, profile, &mut facts, now, false);
        let mut whole = None;
        loaded.decide_bare_at(&made, plain, own, seed, now, &mut whole);
        let (bare, _) = whole.expect("the decision");
        let first = picked(&bare.decision).and_then(|pick| {
            let first = pick.targets.first().ok_or(Unplaced::NoWorkers)?;
            Ok((*first, pick.trace.lifted))
        });
        assert_eq!(target, first, "seed {seed}");
        match target {
            Ok((target, _)) => {
                placed.insert(target.position as usize);
            }
            Err(Unplaced::Shed { emptied_by, .. }) => {
                emptied.insert(emptied_by);
            }
            Err(other) => panic!("seed {seed}: {other:?}"),
        }
    }
    (placed, emptied)
}

fn held_to_its_decision(engine: &'static InProcess, lists: &[Listed]) -> Vec<&'static str> {
    let mut refused = BTreeSet::new();
    for &(size, how, away) in lists {
        let list = pool(size);
        for &at in away {
            match how {
                Away::Over => {
                    list[at].set_overloaded(true);
                }
                Away::NotReady => list[at].set_status(WorkerStatus::NotReady),
                Away::Tripped => trip(&list[at]),
            }
        }
        let (placed, emptied) = held_over(engine, &list);
        refused.extend(emptied);
        let stand = size - away.len();
        if stand > 0 {
            let missed = away.iter().any(|at| placed.contains(at));
            assert!(!missed, "{placed:?} over {size}, {how:?} {away:?}");
        }
        if stand > 2 {
            assert!(placed.len() > 1, "{placed:?} over {size}, {how:?} {away:?}");
        }
    }
    refused.into_iter().collect()
}

/// The caller must keep the feed alive and stop the task.
fn reported(document: &PolicySpec) -> (&'static InProcess, TestFeed, AbortHandle) {
    let engine = hosted(engine_of(document));
    let reports: HashMap<_, _> = (0..64)
        .map(|at| {
            let url = format!("http://worker-{at}:8000");
            (url, one_rank_load(1_000 * (at % 3), 0.1, 1_000.0))
        })
        .collect();
    let mut channel = None;
    let feed = TestFeed::attached_to(|loads| channel = loads);
    feed.publish(&reports);
    engine.set_loads(channel.expect("the feed's channel"));
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    (engine, feed, task.abort_handle())
}

#[tokio::test(start_paused = true)]
async fn the_place_drawn_is_the_bare_decisions_first_target_at_one_seed() {
    let lists: [Listed; 17] = [
        (1, Away::Over, &[]),
        (2, Away::Over, &[]),
        (3, Away::Over, &[]),
        (4, Away::Over, &[]),
        (5, Away::Over, &[]),
        (7, Away::Over, &[]),
        (8, Away::Over, &[]),
        (64, Away::Over, &[]),
        (8, Away::Over, &[3]),
        (64, Away::Over, &[1, 17, 40]),
        (8, Away::NotReady, &[2]),
        (4, Away::NotReady, &[1]),
        (8, Away::Tripped, &[6]),
        (4, Away::Tripped, &[0]),
        (8, Away::Over, &EVERY),
        (3, Away::Over, &[0, 1, 2]),
        (8, Away::NotReady, &EVERY),
    ];
    let (lifting, _fed, task) = reported(&stock());
    let mut document = stock();
    document.bindings[0].overload = Some(OverloadSpec {
        shed_when_all_vetoed: true,
        ..OverloadSpec::default()
    });
    let (shedding, _fed_too, task_too) = reported(&document);
    // Each task's first step takes its channel and keeps the snapshot.
    sleep(Duration::from_millis(1)).await;
    assert!(lifting.loads.newest().is_some() && shedding.loads.newest().is_some());
    let (placed, _) = held_over(lifting, &pool(3));
    assert_eq!(placed.into_iter().collect::<Vec<_>>(), [0, 1]);
    assert_eq!(held_to_its_decision(lifting, &lists), ["healthy"]);
    let (ranks, _) = engines(&[4, 4]);
    let (placed, emptied) = held_over(lifting, &ranks);
    assert!(placed.len() > 2 && emptied.is_empty(), "{placed:?}");
    let emptied = held_to_its_decision(shedding, &lists);
    assert_eq!(emptied, ["healthy", "not-overloaded"]);
    task.abort();
    task_too.abort();
    let list = pool(8);
    for (at, worker) in list.iter().enumerate() {
        (0..at).for_each(|_| worker.increment_load());
    }
    let both = hosted(two_by(&["least-load", "least-requests"]));
    let (placed, emptied) = held_over(both, &list);
    assert!(placed.len() > 2 && emptied.is_empty(), "{placed:?}");
    assert!(!placed.contains(&7), "{placed:?}");
}

#[test]
fn a_request_placed_by_its_draw_owes_its_send_and_names_a_worker_that_stands() {
    let engine = hosted(engine_of(&stock()));
    let ids = || engine.leases.0.load(atomic::Ordering::Relaxed);
    let before = ids();
    for over in [None, Some(5)] {
        let list = pool(8);
        if let Some(at) = over {
            list[at].set_overloaded(true);
        }
        let members = PublishedList::new(Arc::clone(&list));
        let mut placed = BTreeSet::new();
        for _ in 0..64 {
            let request = stated(&members, Prompt::NONE);
            let mut placement = engine.place(&request).expect("a placement");
            let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
            let at = list.iter().position(taken).expect("a worker of the list");
            assert_ne!(Some(at), over, "a worker over its threshold");
            assert!(placement.owes_events(), "the send is owed");
            assert_eq!(placement.profile, "power_of_two");
            assert!(placement.routing_key.is_none() && placement.decode.is_none());
            let id = placement.id();
            let held = counted(engine, id).0[0];
            placement.sent(Side::Single);
            assert_eq!(counted(engine, id).0[0], held + 1, "one send is counted");
            placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
            placed.insert(at);
        }
        assert!(placed.len() > 2, "{placed:?}");
    }
    assert_eq!(ids(), before, "no lease takes an id");
}

#[tokio::test(start_paused = true)]
async fn a_draw_reads_the_loads_the_engines_task_keeps_without_converting() {
    let engine = hosted(engine_of(&stock()));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let list = pool(8);
    let members = PublishedList::with_summary(
        Arc::clone(&list),
        smg_worker::runtime::PoolRoutingSummary::from_workers(&list),
    );
    let reports: HashMap<_, _> = (0..8)
        .map(|at| {
            let queued = if at == 5 { 90_000 } else { 0 };
            let url = format!("http://worker-{at}:8000");
            (url, one_rank_load(queued, 0.1, 1_000.0))
        })
        .collect();
    let mut channel = None;
    let feed = TestFeed::attached_to(|loads| channel = loads);
    feed.publish(&reports);
    engine.set_loads(channel.expect("the feed's channel"));
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    sleep(Duration::from_millis(1)).await;
    assert_eq!(engine.conversions(members.lent()), 0);
    let request = stated(&members, Prompt::NONE);
    for turn in 0..64 {
        let placement = engine.place(&request).expect("a placement");
        assert!(!Arc::ptr_eq(&placement.worker, &list[5]), "turn {turn}");
    }
    assert_eq!(
        engine.conversions(members.lent()),
        0,
        "draws never convert the list"
    );
    task.abort();
}

#[test]
fn a_request_no_worker_can_take_is_refused_as_its_decision_refuses() {
    let engine = hosted(engine_of(&stock()));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let ids = || engine.leases.0.load(atomic::Ordering::Relaxed);
    let before = ids();
    let list = pool(8);
    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let request = stated(&members, Prompt::NONE);
    let refused = engine.place(&request).err();
    let Some(Unplaced::Shed {
        reason, emptied_by, ..
    }) = refused
    else {
        panic!("a shed: {refused:?}");
    };
    assert_eq!((reason, emptied_by), (ShedReason::NoEndpoints, "healthy"));
    assert_eq!(ids(), before, "no lease takes an id");
}

#[test]
fn a_request_of_a_model_with_no_place_is_declined_under_its_binding() {
    let mut document = stock();
    "model-b".clone_into(&mut document.bindings[0].matcher.model);
    let engine = hosted(engine_of(&document));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let members = PublishedList::new(pool(8));
    let request = stated(&members, Prompt::NONE);
    let refused = engine.place(&request).err();
    let Some(Unplaced::Shed {
        reason, emptied_by, ..
    }) = refused
    else {
        panic!("a shed: {refused:?}");
    };
    assert_eq!((reason, emptied_by), (ShedReason::PolicyDeclined, BINDING));
}

#[test]
fn a_request_with_a_rule_or_a_retry_is_asked_its_decision() {
    let engine = hosted(engine_of(&stock()));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let only = worker_id(list[6].as_ref());
    let admits = |worker: &dyn Worker| worker_id(worker) == only;
    let tried: Vec<WorkerId> = list
        .iter()
        .map(|worker| worker_id(worker.as_ref()))
        .filter(|&id| id != only)
        .collect();
    for _ in 0..32 {
        let ruled = PlaceRequest {
            admits: Some(&admits),
            ..stated(&members, Prompt::NONE)
        };
        let placement = engine.place(&ruled).expect("a placement");
        assert_eq!(placement.id(), only, "the rule's one worker");
        let retried = PlaceRequest {
            attempt: 1,
            tried: &tried,
            ..stated(&members, Prompt::NONE)
        };
        let placement = engine.place(&retried).expect("a placement");
        assert_eq!(placement.id(), only, "the one worker not tried");
    }
}

#[test]
fn a_stage_that_panics_in_the_draw_costs_its_request_alone() {
    let engine = hosted(beside(true));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let members = PublishedList::new(pool(8));
    let request = stated(&members, Prompt::NONE);
    let refused = engine.place(&request).expect_err("the stage panicked");
    assert!(
        matches!(refused, Unplaced::Refused(DecisionRefused::Faulted)),
        "{refused:?}"
    );
    assert_eq!(engine.faults(), 1);
}

fn report_only_spec(shed: bool) -> PolicySpec {
    use crate::document::{PolicySettings, RoutingSettings};

    let settings = RoutingSettings {
        policy: PolicySettings::of_label("power_of_two").expect("a policy"),
        worker_overload_protection: true,
        worker_overload_waiting_requests: Some(8),
        worker_overload_token_usage: Some(0.8),
        worker_overload_shed: shed,
        ..RoutingSettings::default()
    };
    let mut document = settings.policy_document().expect("settings build");
    document.generation = 1;
    document
}

fn snapshot_of(reports: &HashMap<String, WorkerLoadResponse>) -> Arc<LoadSnapshot> {
    let mut channel = None;
    let feed = TestFeed::attached_to(|loads| channel = loads);
    feed.publish(reports);
    Arc::clone(&channel.expect("channel").borrow())
}

#[test]
fn a_report_only_load_limit_draws_unleased_and_enforces_verdicts() {
    use std::cell::Cell;

    use crate::engine::decision::LiftedVeto;

    for n in [8usize, 64] {
        let engine = hosted(engine_of(&report_only_spec(false)));
        assert_eq!(first_under(engine), SingleFirst::Drawn);
        assert!(engine.loaded().document.owes_sends_alone);
        assert!(!engine.standing_spec().engine().ends_sends());

        let ids = || engine.leases.0.load(atomic::Ordering::Relaxed);
        let before = ids();
        let list = pool(n);
        let members = PublishedList::new(Arc::clone(&list));
        for _ in 0..32 {
            let mut placement = engine
                .place(&stated(&members, Prompt::NONE))
                .expect("unreported places");
            assert!(!placement.leased());
            placement.sent(Side::Single);
        }
        assert_eq!(ids(), before, "no lease id taken before reports");
        let total: u64 = list
            .iter()
            .map(|w| counted(engine, worker_id(w.as_ref())).0[0])
            .sum();
        assert_eq!(total, 32);

        let overloaded_idx: BTreeSet<usize> = [0, 3].into_iter().collect();
        let overloaded_ids: BTreeSet<WorkerId> = overloaded_idx
            .iter()
            .map(|&i| worker_id(list[i].as_ref()))
            .collect();
        let reports: HashMap<_, _> = (0..n)
            .map(|i| {
                let kv = if overloaded_idx.contains(&i) {
                    0.9
                } else {
                    0.2
                };
                (list[i].url().to_owned(), one_rank_load(0, kv, 1_000.0))
            })
            .collect();
        engine.reported(&snapshot_of(&reports), Instant::now());

        for _ in 0..64 {
            let mut placement = engine
                .place(&stated(&members, Prompt::NONE))
                .expect("healthy workers remain");
            assert!(!placement.leased());
            assert!(
                !overloaded_ids.contains(&placement.id()),
                "size {n}: overloaded worker picked"
            );
            placement.sent(Side::Single);
        }
        let admits = |_: &dyn Worker| true;
        for _ in 0..32 {
            let ruled = PlaceRequest {
                admits: Some(&admits),
                ..stated(&members, Prompt::NONE)
            };
            let placement = engine.place(&ruled).expect("ruled avoids overloaded");
            assert!(!overloaded_ids.contains(&placement.id()));
        }
        assert_eq!(ids(), before, "still no lease id taken with reports");

        let all_over: HashMap<_, _> = (0..n)
            .map(|i| (list[i].url().to_owned(), one_rank_load(0, 0.95, 1_000.0)))
            .collect();
        engine.reported(&snapshot_of(&all_over), Instant::now());
        let lifted = Cell::new(LiftedVeto::None);
        let mut req = stated(&members, Prompt::NONE);
        req.lifted_veto_kept = Some(&lifted);
        let placement = engine.place(&req).expect("steers on all overloaded");
        assert!(!placement.leased());
        assert_eq!(lifted.get(), LiftedVeto::Overload);

        let all_ok: HashMap<_, _> = (0..n)
            .map(|i| (list[i].url().to_owned(), one_rank_load(0, 0.2, 1_000.0)))
            .collect();
        engine.reported(&snapshot_of(&all_ok), Instant::now());
        let lifted = Cell::new(LiftedVeto::None);
        let mut req = stated(&members, Prompt::NONE);
        req.lifted_veto_kept = Some(&lifted);
        let placement = engine.place(&req).expect("recovered places cleanly");
        assert!(!placement.leased());
        assert_eq!(lifted.get(), LiftedVeto::None);
    }

    let shed_engine = hosted(engine_of(&report_only_spec(true)));
    assert_eq!(first_under(shed_engine), SingleFirst::Drawn);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let _ = shed_engine
        .place(&stated(&members, Prompt::NONE))
        .expect("unreported");
    let all_over: HashMap<_, _> = (0..8)
        .map(|i| (list[i].url().to_owned(), one_rank_load(0, 0.95, 1_000.0)))
        .collect();
    shed_engine.reported(&snapshot_of(&all_over), Instant::now());
    let err = shed_engine
        .place(&stated(&members, Prompt::NONE))
        .expect_err("sheds when all overloaded");
    assert!(
        matches!(
            err,
            Unplaced::Shed {
                reason: ShedReason::Saturated,
                ..
            }
        ),
        "{err:?}"
    );
}

#[test]
fn a_report_only_load_limit_reload_to_send_reading_counts_only_after_push() {
    use crate::document::spec::Admission;

    let engine = hosted(engine_of(&report_only_spec(false)));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let mut pre = engine
        .place(&stated(&members, Prompt::NONE))
        .expect("gen 1 places unleased");
    assert!(!pre.leased());
    pre.sent(Side::Single);

    let mut next = stock();
    next.generation = 2;
    let admission: Admission = serde_json::from_value(serde_json::json!({
        "share": 1.0,
        "load_limits": { "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": { "retry_after_s": { "min": 1, "max": 2 }, "queues": [{ "size": 4, "timeout_ms": 1000 }] }
    }))
    .expect("valid admission");
    next.admissions.insert("lim".to_owned(), admission);
    next.bindings[0].admission = Some("lim".to_owned());
    let applied =
        AppliedSpec::validate_in(&next, &StageRegistry::builtin().holding_requests(), &[])
            .expect("gen 2");
    engine.apply(applied).expect("apply gen 2");
    assert!(engine.standing_spec().engine().ends_sends());

    let mut post = engine
        .place(&stated(&members, Prompt::NONE))
        .expect("gen 2 places");
    assert!(post.leased());
    post.sent(Side::Single);
    let used = |e: &InProcess| {
        let mut total = 0.0;
        e.admission_load_limits(|u| total += u.used);
        total
    };
    engine.upkeep(Instant::now());
    assert_eq!(
        used(engine),
        1.0,
        "live gen 1 report-only send is excluded before drop"
    );
    drop(pre);
    engine.upkeep(Instant::now());
    assert_eq!(used(engine), 1.0, "only gen 2 send counts after drop");
    post.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    engine.upkeep(Instant::now());
    assert_eq!(used(engine), 0.0, "gen 2 end clears its send");
}

#[test]
fn a_report_only_veto_counter_tracks_membership_leave_and_sweep() {
    let engine = hosted(engine_of(&report_only_spec(false)));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let list_a = pool(8);
    let bad = worker_id(list_a[1].as_ref());
    let list_b: Arc<[Arc<dyn Worker>]> = Arc::from(
        list_a
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != 1)
            .map(|(_, w)| Arc::clone(w))
            .collect::<Vec<_>>(),
    );
    let members_a = PublishedList::new(Arc::clone(&list_a));
    let _ = engine
        .place(&stated(&members_a, Prompt::NONE))
        .expect("joins list_a");
    let reports: HashMap<_, _> = (0..8)
        .map(|i| {
            let kv = if i == 1 { 0.95 } else { 0.2 };
            (list_a[i].url().to_owned(), one_rank_load(0, kv, 1_000.0))
        })
        .collect();
    engine.reported(&snapshot_of(&reports), Instant::now());
    engine.admitted_swept(Instant::now());
    for _ in 0..48 {
        let placed = engine
            .place(&stated(&members_a, Prompt::NONE))
            .expect("places after sweep");
        assert_ne!(placed.id(), bad, "sweep preserves report veto");
    }

    drop(members_a);
    drop(list_a);
    let members_b = PublishedList::new(Arc::clone(&list_b));
    let _ = engine
        .place(&stated(&members_b, Prompt::NONE))
        .expect("joins list_b");
    engine.admitted_swept(Instant::now());
    let loaded = engine.loaded();
    let own_b = loaded.members_of(members_b.lent());
    let facts = RequestFacts {
        model: MODEL,
        ..RequestFacts::default()
    };
    use crate::engine::in_process::admitted::DrawnVerdicts;

    assert!(
        matches!(
            loaded.drawn_verdicts(&facts, own_b, None, Instant::now()),
            DrawnVerdicts::AllClear
        ),
        "retiring the overloaded worker restores the zero-veto fast path"
    );
}

#[test]
fn a_report_only_small_pool_veto_matches_ordinary_decision_without_bias() {
    for (size, vetoed, seeds) in [
        (3usize, vec![0usize], 2_000u64),
        (8, vec![3, 7], 512),
        (8, vec![0, 1, 2, 3, 4, 5, 6], 128),
        (8, vec![0, 1, 2, 3, 4, 5, 6, 7], 64),
        (16, vec![0, 3, 7], 256),
        (64, vec![0, 3, 17, 42], 128),
    ] {
        let engine = hosted(engine_of(&report_only_spec(false)));
        assert_eq!(first_under(engine), SingleFirst::Drawn);
        let list = pool(size);
        let members = PublishedList::with_summary(
            Arc::clone(&list),
            smg_worker::runtime::PoolRoutingSummary::from_workers(&list),
        );
        let _ = engine
            .place(&stated(&members, Prompt::NONE))
            .expect("joins admission");
        let vetoed_set: BTreeSet<usize> = vetoed.into_iter().collect();
        let reports: HashMap<_, _> = (0..size)
            .map(|i| {
                let kv = if vetoed_set.contains(&i) { 0.95 } else { 0.2 };
                (list[i].url().to_owned(), one_rank_load(0, kv, 1_000.0))
            })
            .collect();
        engine.reported(&snapshot_of(&reports), Instant::now());

        let loaded = engine.loaded();
        let spec = &loaded.document.spec;
        let own = loaded.members_of(members.lent());
        let (profile, _) = own.alone(spec, MODEL).expect("list profile");
        let request = stated(&members, Prompt::NONE);
        let call = Call::default();
        let made = Made::asked(loaded, &request, &call);
        let plain = made.plain().expect("plain request");
        let mut picks_of_row1 = 0u64;
        for seed in 0..seeds {
            let now = Instant::now();
            let mut facts = made.bare(plain, seed).facts;
            let drawn = loaded.place_drawn(own, profile, &mut facts, now, false);
            let mut whole = None;
            loaded.decide_bare_at(&made, plain, own, seed, now, &mut whole);
            let (bare, _) = whole.expect("ordinary decision");
            let ordinary = picked(&bare.decision).and_then(|pick| {
                let first = pick.targets.first().ok_or(Unplaced::NoWorkers)?;
                Ok((*first, pick.trace.lifted))
            });
            assert_eq!(
                drawn, ordinary,
                "size={size} vetoed={vetoed_set:?} seed={seed}"
            );
            if vetoed_set.len() < size {
                if let Ok((target, _)) = drawn {
                    assert!(
                        !vetoed_set.contains(&(target.position as usize)),
                        "vetoed row picked"
                    );
                    if size == 3 && target.position == 1 {
                        picks_of_row1 += 1;
                    }
                }
            }
        }
        if size == 3 {
            assert!(
                (920..=1_080).contains(&picks_of_row1),
                "3-worker tied veto split skewed: row 1 picked {picks_of_row1} of {seeds}"
            );
        }
    }
}

#[test]
fn a_passed_request_under_report_only_drawn_skips_local_verdicts() {
    let engine = hosted(engine_of(&report_only_spec(true)));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    for size in [8usize, 16] {
        let list = pool(size);
        let members = PublishedList::with_summary(
            Arc::clone(&list),
            smg_worker::runtime::PoolRoutingSummary::from_workers(&list),
        );
        let _ = engine
            .place(&stated(&members, Prompt::NONE))
            .expect("unreported joins");
        let all_over: HashMap<_, _> = (0..size)
            .map(|i| (list[i].url().to_owned(), one_rank_load(0, 0.95, 1_000.0)))
            .collect();
        engine.reported(&snapshot_of(&all_over), Instant::now());

        let err = engine
            .place(&stated(&members, Prompt::NONE))
            .expect_err("unpassed sheds");
        assert!(matches!(
            err,
            Unplaced::Shed {
                reason: ShedReason::Saturated,
                ..
            }
        ));

        let passed = PlaceRequest {
            passed: true,
            ..stated(&members, Prompt::NONE)
        };
        assert!(
            engine.place(&passed).is_ok(),
            "size={size}: passed request must bypass local report verdicts"
        );
        let admits = |_: &dyn Worker| true;
        let passed_ruled = PlaceRequest {
            passed: true,
            admits: Some(&admits),
            ..stated(&members, Prompt::NONE)
        };
        assert!(
            engine.place(&passed_ruled).is_ok(),
            "size={size}: passed ruled request must bypass local report verdicts"
        );
    }
}

#[test]
fn a_report_only_load_limit_reading_request_tokens_stays_off_drawn_fast_path() {
    use crate::document::spec::Admission;

    let mut base = report_only_spec(true);
    let queued_only: Admission = serde_json::from_value(serde_json::json!({
        "load_limits": {
            "single": [{
                "limit": 100,
                "metrics": [{ "name": "load.queued" }]
            }]
        }
    }))
    .expect("valid admission");
    base.admissions.clear();
    base.admissions.insert("req".to_owned(), queued_only);
    base.bindings[0].admission = Some("req".to_owned());
    let base_engine = hosted(engine_of(&base));
    assert_eq!(
        first_under(base_engine),
        SingleFirst::Drawn,
        "draw-eligible preset with load.queued and overload shedding stays on Drawn"
    );

    let mut with_req = base;
    let with_tokens: Admission = serde_json::from_value(serde_json::json!({
        "load_limits": {
            "single": [{
                "limit": 100,
                "metrics": [
                    { "name": "load.queued" },
                    { "name": "request.prompt_tokens" }
                ]
            }]
        }
    }))
    .expect("valid admission");
    with_req.admissions.insert("req".to_owned(), with_tokens);
    let engine = hosted(engine_of(&with_req));
    assert_ne!(
        first_under(engine),
        SingleFirst::Drawn,
        "adding only request.prompt_tokens moves off Drawn"
    );
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let _ = engine
        .place(&stated(&members, Prompt::NONE))
        .expect("unreported");
    let reports: HashMap<_, _> = (0..4)
        .map(|i| {
            (
                list[i].url().to_owned(),
                one_rank_load_reqs_only(50, 0.2, 1_000.0),
            )
        })
        .collect();
    engine.reported(&snapshot_of(&reports), Instant::now());
    let small = vec![1u32; 20];
    assert!(engine
        .place(&stated(
            &members,
            Prompt {
                tokens: Some(&small),
                ..Prompt::NONE
            }
        ))
        .is_ok());
    let large = vec![1u32; 60];
    assert!(matches!(
        engine.place(&stated(
            &members,
            Prompt {
                tokens: Some(&large),
                ..Prompt::NONE
            }
        )),
        Err(Unplaced::Shed {
            reason: ShedReason::Saturated,
            ..
        })
    ));
}

#[test]
fn a_ruled_report_only_draw_clears_worker_overload_when_no_worker_is_vetoed() {
    for hear_no_report in [false, true] {
        let engine = hosted(engine_of(&report_only_spec(false)));
        assert_eq!(first_under(engine), SingleFirst::Drawn);
        let list = pool(16);
        list[0].set_overloaded(true);
        let members = PublishedList::new(Arc::clone(&list));
        let _ = engine
            .place(&stated(&members, Prompt::NONE))
            .expect("joins admission");
        if hear_no_report {
            engine
                .standing_spec()
                .engine()
                .admitted()
                .expect("admitted")
                .hear_no_report();
        } else {
            let reports: HashMap<_, _> = (0..16)
                .map(|i| (list[i].url().to_owned(), one_rank_load(0, 0.2, 1_000.0)))
                .collect();
            engine.reported(&snapshot_of(&reports), Instant::now());
        }

        let loaded = engine.loaded();
        let spec = &loaded.document.spec;
        let own = loaded.members_of(members.lent());
        let (profile, _) = own.alone(spec, MODEL).expect("list profile");
        let request = stated(&members, Prompt::NONE);
        let call = Call::default();
        let made = Made::asked(loaded, &request, &call);
        let plain = made.plain().expect("plain request");
        let admits = |_: &dyn Worker| true;
        for seed in 0..128u64 {
            let now = Instant::now();
            let mut facts = made.bare(plain, seed).facts;
            let drawn = loaded
                .place_drawn_ruled(own, profile, &mut facts, now, false, &admits)
                .expect("ruled draw succeeds");
            let mut whole = None;
            loaded.decide_bare_at(&made, plain, own, seed, now, &mut whole);
            let (bare, _) = whole.expect("ordinary decision");
            let ordinary = *picked(&bare.decision)
                .expect("ordinary pick")
                .targets
                .first()
                .expect("ordinary target");
            assert_eq!(
                drawn, ordinary,
                "hear_no_report={hear_no_report} seed={seed}"
            );
            if seed == 38 {
                if hear_no_report {
                    assert_ne!(drawn.position, 0, "hear_no_report retains worker overload");
                } else {
                    assert_eq!(
                        drawn.position, 0,
                        "all-clear report-only verdict overrides worker overload"
                    );
                }
            }
        }
    }
}

#[test]
fn an_unadmitted_single_draw_does_not_disable_prefill_load_limits_on_the_same_list() {
    for with_single_admission in [false, true] {
        let mut admissions = serde_json::json!({
            "pd_lim": {
                "load_limits": {
                    "prefill": [{ "limit": 5, "metrics": [{ "name": "load.queued" }] }]
                }
            }
        });
        let single_binding = if with_single_admission {
            admissions.as_object_mut().expect("object").insert(
                "single_lim".to_owned(),
                serde_json::json!({
                    "load_limits": {
                        "single": [{ "limit": 100, "metrics": [{ "name": "load.queued" }] }]
                    }
                }),
            );
            serde_json::json!({
                "match": { "model": MODEL },
                "profile": "power_of_two",
                "admission": "single_lim"
            })
        } else {
            serde_json::json!({
                "match": { "model": MODEL },
                "profile": "power_of_two"
            })
        };
        let doc: PolicySpec = serde_json::from_value(serde_json::json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": {
                "power_of_two": {
                    "filter": ["healthy", "not-overloaded"],
                    "score": ["least-load"],
                    "pick": "power-of-two"
                },
                "p": {
                    "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                    "pick": "round-robin"
                },
                "d": {
                    "filter": ["healthy", "not-overloaded"],
                    "pick": "round-robin"
                }
            },
            "admissions": admissions,
            "bindings": [
                {
                    "match": { "model": MODEL },
                    "plan": "pd-pair",
                    "profile": { "prefill": "p", "decode": "d" },
                    "admission": "pd_lim"
                },
                single_binding
            ]
        }))
        .expect("valid dual-binding spec");
        let engine = hosted(engine_of(&doc));
        assert_eq!(first_under(engine), SingleFirst::Drawn);

        let prefills = pool(4);
        let shared = PublishedList::new(Arc::clone(&prefills));
        let decodes = PublishedList::new([ready_worker("http://decode-0:8000", MODEL)].into());
        let classes = PartnerClasses::number(1, [&[0_u32, 1, 2, 3][..], &[0][..]]);

        assert!(
            engine.place(&stated(&shared, Prompt::NONE)).is_ok(),
            "with_single_admission={with_single_admission}: single draw places first"
        );
        let reports: HashMap<_, _> = (0..4)
            .map(|i| {
                (
                    prefills[i].url().to_owned(),
                    one_rank_load_reqs_only(10, 0.2, 1_000.0),
                )
            })
            .collect();
        engine.reported(&snapshot_of(&reports), Instant::now());

        assert!(
            engine.place(&stated(&shared, Prompt::NONE)).is_ok(),
            "with_single_admission={with_single_admission}: single stays under its own limit"
        );
        let pair = PairLists {
            decode: decodes.lent(),
            ..pair_of(&shared, &classes)
        };
        let err = engine
            .place(&PlaceRequest::of(MODEL, WorkerLists::Pair(pair)))
            .expect_err("prefill load limit must shed pair on shared list");
        assert!(
            matches!(
                err,
                Unplaced::Shed {
                    reason: ShedReason::Saturated,
                    ..
                }
            ),
            "with_single_admission={with_single_admission}: unexpected err {err:?}"
        );
    }
}

#[test]
fn a_veto_moved_by_a_targeted_restate_holds_on_ordinary_verdicts_until_a_sweep_writes_the_bitmap() {
    use std::sync::atomic::{AtomicU8, Ordering::SeqCst};

    use smg_worker::test_support::{panicking_reads, PANIC_ROUTING_STATE};

    use crate::engine::{decision::Target, in_process::admitted::DrawnVerdicts};

    let engine = hosted(engine_of(&report_only_spec(false)));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let mask = Arc::new(AtomicU8::new(0));
    let mut workers: Vec<Arc<dyn Worker>> = pool(4).to_vec();
    workers[0] = panicking_reads(Arc::clone(&workers[0]), Arc::clone(&mask));
    let list: Arc<[Arc<dyn Worker>]> = Arc::from(workers);
    let bad = worker_id(list[0].as_ref());
    let members = PublishedList::new(Arc::clone(&list));
    let _ = engine
        .place(&stated(&members, Prompt::NONE))
        .expect("joins admission");

    let mut feed_channel = None;
    let feed = TestFeed::attached_to(|loads| feed_channel = loads);
    let channel = feed_channel.expect("channel");
    let ok_reports: HashMap<_, _> = (0..4)
        .map(|i| (list[i].url().to_owned(), one_rank_load(0, 0.2, 1_000.0)))
        .collect();
    feed.publish(&ok_reports);
    engine.reported(&Arc::clone(&channel.borrow()), Instant::now());

    mask.store(PANIC_ROUTING_STATE, SeqCst);
    let faults_before = engine.held.upkeep.load(atomic::Ordering::Relaxed);
    let over_reports: HashMap<_, _> = (0..4)
        .map(|i| {
            let kv = if i == 0 { 0.95 } else { 0.2 };
            (list[i].url().to_owned(), one_rank_load(0, kv, 1_000.0))
        })
        .collect();
    feed.publish(&over_reports);
    engine.reported(&Arc::clone(&channel.borrow()), Instant::now());
    assert!(
        engine.held.upkeep.load(atomic::Ordering::Relaxed) > faults_before,
        "readiness panic must trigger during report publication"
    );
    mask.store(0, SeqCst);

    let loaded = engine.loaded();
    let admitted = loaded.document.spec.engine().admitted().expect("admitted");
    let target = Target {
        id: bad,
        dp_rank: 0,
        position: 0,
        ..Target::default()
    };
    let _ = admitted.restated_of(&target, &loaded.clock, Instant::now());

    let own = loaded.members_of(members.lent());
    let facts = RequestFacts {
        model: MODEL,
        ..RequestFacts::default()
    };
    let avoids_bad = || {
        (0..64).all(|_| {
            let placed = engine.place(&stated(&members, Prompt::NONE));
            placed.expect("places healthy worker").id() != bad
        })
    };
    assert!(
        matches!(
            loaded.drawn_verdicts(&facts, own, None, Instant::now()),
            DrawnVerdicts::Fallback
        ),
        "a targeted restate writes no bitmap: its veto leaves the draw on the ordinary verdicts"
    );
    assert!(
        avoids_bad(),
        "vetoed worker must not be selected after targeted restate"
    );
    engine.admitted_swept(Instant::now());
    match loaded.drawn_verdicts(&facts, own, None, Instant::now()) {
        DrawnVerdicts::Refused(set) => {
            assert!(set.is_refused(0), "the sweep must refuse worker 0's row");
        }
        _ => panic!("expected RefusedSet after the sweep"),
    }
    assert!(
        avoids_bad(),
        "vetoed worker must not be selected from the bitmap"
    );

    mask.store(PANIC_ROUTING_STATE, SeqCst);
    feed.publish(&ok_reports);
    engine.reported(&Arc::clone(&channel.borrow()), Instant::now());
    mask.store(0, SeqCst);
    let _ = admitted.restated_of(&target, &loaded.clock, Instant::now());
    assert!(
        matches!(
            loaded.drawn_verdicts(&facts, own, None, Instant::now()),
            DrawnVerdicts::Fallback
        ),
        "a targeted restate that lifts the last veto leaves the bitmap's refused row to a sweep"
    );
    engine.admitted_swept(Instant::now());
    assert!(
        matches!(
            loaded.drawn_verdicts(&facts, own, None, Instant::now()),
            DrawnVerdicts::AllClear
        ),
        "the sweep must open worker 0's row"
    );
}

#[test]
fn a_non_draw_policy_does_not_register_a_report_refused_bitmap() {
    use crate::{
        document::{PolicySettings, RoutingSettings},
        engine::in_process::admitted::DrawnVerdicts,
    };

    let settings = RoutingSettings {
        policy: PolicySettings::of_label("least_load").expect("a policy"),
        worker_overload_protection: true,
        worker_overload_waiting_requests: Some(8),
        worker_overload_token_usage: Some(0.8),
        ..RoutingSettings::default()
    };
    let mut non_draw_doc = settings.policy_document().expect("settings build");
    non_draw_doc.generation = 1;
    let non_draw = hosted(engine_of(&non_draw_doc));
    assert_ne!(first_under(non_draw), SingleFirst::Drawn);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let _ = non_draw
        .place(&stated(&members, Prompt::NONE))
        .expect("non-draw places");
    let loaded = non_draw.loaded();
    let own = loaded.members_of(members.lent());
    let (_, word) = own.load_limits[0].get().expect("single slot initialized");
    let (_, _, refused) = word.as_ref().expect("load limits word");
    assert!(
        refused.is_none(),
        "non-draw policy must not allocate a report RefusedSet"
    );

    let drawn_engine = hosted(engine_of(&report_only_spec(false)));
    assert_eq!(first_under(drawn_engine), SingleFirst::Drawn);
    let bad = worker_id(list[0].as_ref());
    let members_a = PublishedList::new(Arc::clone(&list));
    let _ = drawn_engine
        .place(&stated(&members_a, Prompt::NONE))
        .expect("joins list_a");
    let reports: HashMap<_, _> = (0..4)
        .map(|i| {
            let kv = if i == 0 { 0.95 } else { 0.2 };
            (list[i].url().to_owned(), one_rank_load(0, kv, 1_000.0))
        })
        .collect();
    drawn_engine.reported(&snapshot_of(&reports), Instant::now());

    let members_b = PublishedList::new(Arc::clone(&list));
    let _ = drawn_engine
        .place(&stated(&members_b, Prompt::NONE))
        .expect("joins list_b under existing veto");
    let drawn_loaded = drawn_engine.loaded();
    let own_b = drawn_loaded.members_of(members_b.lent());
    let facts = RequestFacts {
        model: MODEL,
        ..RequestFacts::default()
    };
    assert!(
        matches!(
            drawn_loaded.drawn_verdicts(&facts, own_b, None, Instant::now()),
            DrawnVerdicts::Fallback
        ),
        "new draw list joining under existing veto must use Fallback before off-path sync"
    );
    for _ in 0..16 {
        let placed = drawn_engine
            .place(&stated(&members_b, Prompt::NONE))
            .expect("fallback places healthy worker");
        assert_ne!(placed.id(), bad);
    }
    drawn_engine.reported(&snapshot_of(&reports), Instant::now());
    match drawn_loaded.drawn_verdicts(&facts, own_b, None, Instant::now()) {
        DrawnVerdicts::Refused(set) => {
            assert!(
                set.is_refused(0),
                "off-path publication syncs worker 0 into RefusedSet for list_b"
            );
        }
        _ => panic!("expected RefusedSet after off-path publication on list_b"),
    }
    for _ in 0..32 {
        let placed = drawn_engine
            .place(&stated(&members_b, Prompt::NONE))
            .expect("places healthy worker");
        assert_ne!(placed.id(), bad);
    }
}

#[test]
fn a_retry_first_ask_on_a_fresh_list_still_registers_a_report_refused_bitmap() {
    use std::cell::Cell;

    use smg_worker::runtime::PoolRoutingSummary;

    use crate::engine::{in_process::admitted::DrawnVerdicts, records::RECORDS_WRITTEN};

    let variant = |verdicts: DrawnVerdicts<'_>| match verdicts {
        DrawnVerdicts::None => "None",
        DrawnVerdicts::AllClear => "AllClear",
        DrawnVerdicts::Refused(_) => "Refused",
        DrawnVerdicts::Fallback => "Fallback",
    };

    let engine = hosted(engine_of(&report_only_spec(false)));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let list = pool(8);
    let tried = [worker_id(list[0].as_ref())];
    let members =
        PublishedList::with_summary(Arc::clone(&list), PoolRoutingSummary::from_workers(&list));
    let retried = PlaceRequest {
        attempt: 1,
        tried: &tried,
        ..stated(&members, Prompt::NONE)
    };
    let placed = engine.place(&retried).expect("retry places on fresh list");
    assert_ne!(placed.id(), tried[0]);

    let loaded = engine.loaded();
    let own = loaded.members_of(members.lent());
    let facts = RequestFacts {
        model: MODEL,
        ..RequestFacts::default()
    };
    assert_eq!(
        variant(loaded.drawn_verdicts(&facts, own, None, Instant::now())),
        "AllClear",
        "retry-initialized single slot must answer AllClear when no worker is vetoed"
    );
    RECORDS_WRITTEN.with(|written| written.set(0));
    let _ = engine
        .place(&stated(&members, Prompt::NONE))
        .expect("plain draw places healthy worker before reports");
    assert_eq!(
        RECORDS_WRITTEN.with(Cell::get),
        2,
        "plain placement before reports must use the two-row draw path"
    );

    let vetoed = worker_id(list[2].as_ref());
    let reports: HashMap<_, _> = (0..8)
        .map(|i| {
            let kv = if i == 2 { 0.95 } else { 0.2 };
            (list[i].url().to_owned(), one_rank_load(0, kv, 1_000.0))
        })
        .collect();
    engine.reported(&snapshot_of(&reports), Instant::now());
    match loaded.drawn_verdicts(&facts, own, None, Instant::now()) {
        DrawnVerdicts::Refused(set) => {
            assert!(
                set.is_refused(2),
                "retry-initialized RefusedSet must reflect report veto on worker 2"
            );
            assert!(!set.is_refused(0));
        }
        other => panic!("expected Refused, got {}", variant(other)),
    }
    for _ in 0..32 {
        RECORDS_WRITTEN.with(|written| written.set(0));
        let placed = engine
            .place(&stated(&members, Prompt::NONE))
            .expect("plain draw places healthy worker");
        assert_eq!(
            RECORDS_WRITTEN.with(Cell::get),
            2,
            "plain placement under report veto must exercise the two-row bitmap draw"
        );
        assert_ne!(placed.id(), vetoed);
    }

    let members_b =
        PublishedList::with_summary(Arc::clone(&list), PoolRoutingSummary::from_workers(&list));
    let retried_b = PlaceRequest {
        attempt: 1,
        tried: &tried,
        ..stated(&members_b, Prompt::NONE)
    };
    let placed_b = engine
        .place(&retried_b)
        .expect("retry places on fresh list under existing veto");
    assert_ne!(placed_b.id(), tried[0]);
    assert_ne!(placed_b.id(), vetoed);
    let own_b = loaded.members_of(members_b.lent());
    assert_eq!(
        variant(loaded.drawn_verdicts(&facts, own_b, None, Instant::now())),
        "Fallback",
        "retry-initialized list joining under existing veto must use Fallback before off-path sync"
    );
    let placed_b_fallback = engine
        .place(&stated(&members_b, Prompt::NONE))
        .expect("plain fallback avoids vetoed worker on members_b");
    assert_ne!(placed_b_fallback.id(), vetoed);
    engine.reported(&snapshot_of(&reports), Instant::now());
    match loaded.drawn_verdicts(&facts, own_b, None, Instant::now()) {
        DrawnVerdicts::Refused(set) => {
            assert!(
                set.is_refused(2),
                "off-path publication must sync worker 2 into retry-initialized RefusedSet"
            );
            assert!(!set.is_refused(0));
        }
        other => panic!("expected Refused on members_b, got {}", variant(other)),
    }
    RECORDS_WRITTEN.with(|written| written.set(0));
    let placed_b_plain = engine
        .place(&stated(&members_b, Prompt::NONE))
        .expect("plain draw places healthy worker on members_b");
    assert_eq!(
        RECORDS_WRITTEN.with(Cell::get),
        2,
        "plain placement on members_b must exercise the two-row bitmap draw"
    );
    assert_ne!(placed_b_plain.id(), vetoed);
}

#[test]
fn a_failed_join_after_rebinding_keeps_report_refused_dirty_until_senders_sync() {
    use std::sync::atomic::{AtomicU8, Ordering::SeqCst};

    use smg_worker::{
        runtime::PoolRoutingSummary,
        test_support::{panicking_reads, PANIC_URL},
    };

    use crate::engine::in_process::admitted::DrawnVerdicts;

    let variant = |verdicts: DrawnVerdicts<'_>| match verdicts {
        DrawnVerdicts::None => "None",
        DrawnVerdicts::AllClear => "AllClear",
        DrawnVerdicts::Refused(_) => "Refused",
        DrawnVerdicts::Fallback => "Fallback",
    };

    for pre_vetoed in [true, false] {
        let engine = hosted(engine_of(&report_only_spec(false)));
        assert_eq!(first_under(engine), SingleFirst::Drawn);
        let list = pool(16);
        list[0].set_overloaded(true);
        let members =
            PublishedList::with_summary(Arc::clone(&list), PoolRoutingSummary::from_workers(&list));
        let tried = [worker_id(list[1].as_ref())];
        let retried = PlaceRequest {
            attempt: 1,
            tried: &tried,
            ..stated(&members, Prompt::NONE)
        };
        let placed = engine
            .place(&retried)
            .expect("retry initializes fresh list");
        assert_ne!(placed.id(), tried[0]);

        let snap_from_original = || {
            let rows: Vec<_> = (0..16)
                .map(|i| {
                    let kv = if i == 0 { 0.95 } else { 0.2 };
                    (list[i].url().to_owned(), one_rank_load(0, kv, 1_000.0))
                })
                .collect();
            LoadSnapshot::from_loads_with_sources_for_test(rows, |url| {
                list.iter().find(|w| w.url() == url).cloned()
            })
        };

        let loaded = engine.loaded();
        let spec = &loaded.document.spec;
        let own = loaded.members_of(members.lent());
        let facts = RequestFacts {
            model: MODEL,
            ..RequestFacts::default()
        };
        if pre_vetoed {
            engine.reported(&snap_from_original(), Instant::now());
            match loaded.drawn_verdicts(&facts, own, None, Instant::now()) {
                DrawnVerdicts::Refused(set) => {
                    assert!(set.is_refused(0), "worker 0 must be vetoed initially");
                    assert!(!set.is_refused(1));
                }
                other => panic!("expected RefusedSet initially, got {}", variant(other)),
            }
        } else {
            assert_eq!(
                variant(loaded.drawn_verdicts(&facts, own, None, Instant::now())),
                "AllClear"
            );
        }

        let replacement: Arc<dyn Worker> = ready_worker(list[0].url(), MODEL);
        let panic_mask = Arc::new(AtomicU8::new(0));
        let panicking = panicking_reads(
            ready_worker("http://panic-join-worker:8000", MODEL),
            Arc::clone(&panic_mask),
        );
        let list2: Arc<[Arc<dyn Worker>]> = Arc::from([replacement, panicking]);
        let members2 = PublishedList::new(Arc::clone(&list2));
        let _ = loaded
            .members_of(members2.lent())
            .records(spec, &loaded.clock);
        panic_mask.store(PANIC_URL, SeqCst);
        let refused = engine
            .place(&stated(&members2, Prompt::NONE))
            .expect_err("second list join must fault on panicking url()");
        assert!(
            matches!(refused, Unplaced::Refused(DecisionRefused::Faulted)),
            "{refused:?}"
        );
        panic_mask.store(0, SeqCst);

        if pre_vetoed {
            engine.reported(&snap_from_original(), Instant::now());
        }
        let verdict = variant(loaded.drawn_verdicts(&facts, own, None, Instant::now()));
        let (profile, _) = own.alone(spec, MODEL).expect("list profile");
        let request = stated(&members, Prompt::NONE);
        let call = Call::default();
        let made = Made::asked(loaded, &request, &call);
        let plain = made.plain().expect("plain request");
        let admits = |_: &dyn Worker| true;
        for seed in 0..128u64 {
            let now = Instant::now();
            let mut facts = made.bare(plain, seed).facts;
            let drawn = loaded
                .place_drawn_ruled(own, profile, &mut facts, now, false, &admits)
                .expect("ruled draw succeeds");
            let mut whole = None;
            loaded.decide_bare_at(&made, plain, own, seed, now, &mut whole);
            let (bare, _) = whole.expect("ordinary decision");
            let ordinary = *picked(&bare.decision)
                .expect("ordinary pick")
                .targets
                .first()
                .expect("ordinary target");
            assert_ne!(
                drawn.position, 0,
                "pre_vetoed={pre_vetoed} seed={seed} verdict={verdict}: ruled draw must not clear worker 0 overload flag or pick worker 0"
            );
            assert_eq!(
                drawn, ordinary,
                "pre_vetoed={pre_vetoed} seed={seed} verdict={verdict}"
            );
        }
        assert_eq!(
            verdict, "Fallback",
            "pre_vetoed={pre_vetoed}: drawn_verdicts must stay Fallback while unpublished sender changes remain dirty"
        );

        let admitted = spec.engine().admitted().expect("admitted");
        let (drops, _) = admitted.swept(&loaded.clock, Instant::now());
        drop(drops);
        engine.reported(&snap_from_original(), Instant::now());
        match loaded.drawn_verdicts(&facts, own, None, Instant::now()) {
            DrawnVerdicts::Refused(set) => {
                assert!(
                    set.is_refused(0),
                    "pre_vetoed={pre_vetoed}: sweep + report restores RefusedSet with worker 0 vetoed"
                );
                assert!(!set.is_refused(1));
            }
            other => panic!(
                "pre_vetoed={pre_vetoed}: expected RefusedSet once sweep publishes senders, got {}",
                variant(other)
            ),
        }
    }
}

#[test]
fn a_first_request_under_a_report_veto_falls_back_until_a_publication_builds_its_bitmap() {
    use std::cell::Cell;

    use smg_worker::runtime::PoolRoutingSummary;

    use crate::engine::{
        framework::{
            admission::{report_refused_probes, report_refused_registered},
            DRAW_BOUND,
        },
        in_process::admitted::DrawnVerdicts,
        records::RECORDS_WRITTEN,
    };

    fn refused_rows(verdicts: DrawnVerdicts<'_>) -> Option<Vec<usize>> {
        match verdicts {
            DrawnVerdicts::Refused(set) => {
                Some((0..40).filter(|&row| set.is_refused(row)).collect())
            }
            DrawnVerdicts::None | DrawnVerdicts::AllClear | DrawnVerdicts::Fallback => None,
        }
    }

    crate::same_seeds_each_run(13_666);
    let engine = hosted(engine_of(&report_only_spec(false)));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let list = pool(32);
    let vetoed = [0, 3].map(|row: usize| worker_id(list[row].as_ref()));
    let reports: HashMap<_, _> = (0..32)
        .map(|row| {
            let kv = if row == 0 || row == 3 { 0.95 } else { 0.2 };
            (list[row].url().to_owned(), one_rank_load(0, kv, 1_000.0))
        })
        .collect();
    let report = || engine.reported(&snapshot_of(&reports), Instant::now());
    // The most rows that one of `count` plain requests writes; none may go to a vetoed worker.
    let most_written = |members: &PublishedList, count: usize| {
        let written = (0..count).map(|_| {
            RECORDS_WRITTEN.with(|written| written.set(0));
            let placed = engine.place(&stated(members, Prompt::NONE));
            let placed = placed.expect("a worker with room").id();
            assert!(!vetoed.contains(&placed), "a vetoed worker took a request");
            RECORDS_WRITTEN.with(Cell::get)
        });
        written.max().expect("a request")
    };

    let members_a =
        PublishedList::with_summary(Arc::clone(&list), PoolRoutingSummary::from_workers(&list));
    let _ = engine
        .place(&stated(&members_a, Prompt::NONE))
        .expect("joins list_a");
    let ((), probes) = report_refused_probes(report);
    assert_eq!(
        probes, 32,
        "the first publication under a veto builds list_a's bitmap"
    );
    let loaded = engine.loaded();
    let admitted = loaded.document.spec.engine().admitted().expect("admitted");
    let facts = RequestFacts {
        model: MODEL,
        ..RequestFacts::default()
    };
    let own_a = loaded.members_of(members_a.lent());
    assert_eq!(
        refused_rows(loaded.drawn_verdicts(&facts, own_a, None, Instant::now())),
        Some(vec![0, 3])
    );

    let members_b =
        PublishedList::with_summary(Arc::clone(&list), PoolRoutingSummary::from_workers(&list));
    let (written, probes) = report_refused_probes(|| most_written(&members_b, 1));
    assert_eq!(
        probes, 0,
        "a first request under a veto reads no worker for a bitmap"
    );
    assert!(
        written <= 2 + DRAW_BOUND,
        "a first request under a veto draws by the ordinary verdicts, yet it wrote {written} rows"
    );
    let own_b = loaded.members_of(members_b.lent());
    let (_, word) = own_b.load_limits[0].get().expect("the single slot");
    let cell = word.as_ref().and_then(|(_, _, cell)| cell.as_ref());
    assert!(
        cell.expect("a drawn list's cell").get().is_none(),
        "a first request builds no bitmap"
    );
    assert_eq!(
        report_refused_registered(admitted),
        (2, true),
        "a bitmap is registered with its list's own key array, not with a copy"
    );
    for own in [own_a, own_b] {
        assert!(
            matches!(
                loaded.drawn_verdicts(&facts, own, None, Instant::now()),
                DrawnVerdicts::Fallback
            ),
            "the draws ask the ordinary verdicts until a publication builds list_b's bitmap"
        );
    }
    assert!(most_written(&members_b, 64) <= 2 + DRAW_BOUND);

    let ((), probes) = report_refused_probes(report);
    assert_eq!(
        probes, 64,
        "a publication builds list_b's bitmap and rewrites list_a's"
    );
    for own in [own_a, own_b] {
        assert_eq!(
            refused_rows(loaded.drawn_verdicts(&facts, own, None, Instant::now())),
            Some(vec![0, 3])
        );
    }
    assert!(most_written(&members_b, 64) <= 2 + DRAW_BOUND);

    let mut wider = list.to_vec();
    wider.push(ready_worker("http://worker-32:8000", MODEL));
    let wider: Arc<[Arc<dyn Worker>]> = Arc::from(wider);
    let members_c =
        PublishedList::with_summary(Arc::clone(&wider), PoolRoutingSummary::from_workers(&wider));
    let (written, probes) = report_refused_probes(|| most_written(&members_c, 1));
    assert_eq!(
        probes, 0,
        "a first request that brings a new worker reads none for a bitmap"
    );
    assert!(written <= 2 + DRAW_BOUND, "it wrote {written} rows");
    let own_c = loaded.members_of(members_c.lent());
    for own in [own_a, own_b, own_c] {
        assert!(
            matches!(
                loaded.drawn_verdicts(&facts, own, None, Instant::now()),
                DrawnVerdicts::Fallback
            ),
            "the draws ask the ordinary verdicts until a sweep builds list_c's bitmap"
        );
    }
    let ((), probes) = report_refused_probes(|| drop(engine.admitted_swept(Instant::now())));
    assert_eq!(
        probes,
        32 + 32 + 33,
        "a sweep builds list_c's bitmap and rewrites the other two"
    );
    for own in [own_a, own_b, own_c] {
        assert_eq!(
            refused_rows(loaded.drawn_verdicts(&facts, own, None, Instant::now())),
            Some(vec![0, 3])
        );
    }
    assert!(most_written(&members_c, 64) <= 2 + DRAW_BOUND);

    drop(members_c);
    drop(engine.admitted_swept(Instant::now()));
    assert_eq!(
        report_refused_registered(admitted),
        (2, true),
        "a sweep forgets the bitmap of a list that is gone"
    );
}

#[tokio::test(start_paused = true)]
async fn the_engines_task_builds_the_bitmap_that_a_first_request_left_unbuilt() {
    use smg_worker::runtime::PoolRoutingSummary;

    use crate::engine::in_process::admitted::DrawnVerdicts;

    let (engine, feed, task) = reported(&report_only_spec(false));
    let list = pool(8);
    let reports: HashMap<_, _> = (0..8)
        .map(|row| {
            let kv = if row == 2 { 0.95 } else { 0.2 };
            (list[row].url().to_owned(), one_rank_load(0, kv, 1_000.0))
        })
        .collect();
    feed.publish(&reports);
    // The task's first step takes its channel and keeps the snapshot.
    sleep(Duration::from_millis(1)).await;
    let members =
        PublishedList::with_summary(Arc::clone(&list), PoolRoutingSummary::from_workers(&list));
    let placed = engine.place(&stated(&members, Prompt::NONE));
    let placed = placed.expect("a worker with room").id();
    assert_ne!(placed, worker_id(list[2].as_ref()));
    let facts = RequestFacts {
        model: MODEL,
        ..RequestFacts::default()
    };
    let loaded = engine.loaded();
    let own = loaded.members_of(members.lent());
    assert!(
        matches!(
            loaded.drawn_verdicts(&facts, own, None, Instant::now()),
            DrawnVerdicts::Fallback
        ),
        "the first request reads no worker for the bitmap"
    );
    tokio::task::yield_now().await;
    let loaded = engine.loaded();
    let own = loaded.members_of(members.lent());
    match loaded.drawn_verdicts(&facts, own, None, Instant::now()) {
        DrawnVerdicts::Refused(set) => assert!(set.is_refused(2) && !set.is_refused(0)),
        _ => panic!("the task builds the bitmap behind the first request, ahead of its upkeep"),
    }
    task.abort();
}

#[derive(Debug)]
struct Seeded;

impl Lifecycle for Seeded {}

impl Scorer for Seeded {
    fn name(&self) -> &'static str {
        "seeded"
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        let mut draw = Draw::for_stage(facts.seed, self.name());
        let pick = draw.below(3);
        for (&row, slot) in kept.iter().zip(out.iter_mut()) {
            let even = candidates[row as usize].position.is_multiple_of(2);
            *slot = match pick {
                0 => f32::from(u8::from(even)),
                1 => f32::from(u8::from(!even)),
                _ => 0.5,
            };
        }
        TieBand::NORMALIZED
    }

    fn row_wise(&self) -> bool {
        true
    }

    fn reads_request(&self) -> bool {
        false
    }
}

fn seeded_engine(two_scorers: bool) -> &'static InProcess {
    let mut stages = StageRegistry::builtin();
    stages
        .scorer("seeded", || Box::new(Seeded))
        .expect("a free name");
    let mut document = stock();
    let profile = document
        .profiles
        .get_mut("power_of_two")
        .expect("the preset's profile");
    profile.score = if two_scorers {
        vec!["seeded".into(), "least-load".into()]
    } else {
        vec!["seeded".into()]
    };
    let applied = AppliedSpec::validate_in(&document, &stages, &[]).expect("validates");
    hosted(InProcess::new(applied))
}

#[test]
fn a_seed_reading_scorer_matches_the_ordinary_draw_across_pool_sizes() {
    use crate::engine::{
        decision::LiftedVeto,
        records::{pick_drawn, Live},
    };

    for two_scorers in [false, true] {
        let engine = seeded_engine(two_scorers);
        if two_scorers {
            assert_eq!(first_under(engine), SingleFirst::Drawn);
        }
        for size in [2usize, 8, 16, 64] {
            let list = pool(size);
            let members = PublishedList::with_summary(
                Arc::clone(&list),
                smg_worker::runtime::PoolRoutingSummary::from_workers(&list),
            );
            let loaded = engine.loaded();
            let spec = &loaded.document.spec;
            let own = loaded.members_of(members.lent());
            let (profile, _) = own.alone(spec, MODEL).expect("the list's word");
            let records = own.records(spec, &loaded.clock);
            let request = stated(&members, Prompt::NONE);
            let call = Call::default();
            let made = Made::asked(loaded, &request, &call);
            let plain = made.plain().expect("a plain request");
            for seed in 0..128u64 {
                let now = Instant::now();
                let mut direct = made.bare(plain, seed).facts;
                let live = Live::of_front(spec.engine(), &loaded.clock, now, None, None)
                    .turning(&own.rotation.0);
                direct.now_micros = live.now_micros();
                let fast = pick_drawn(
                    spec.engine(),
                    records,
                    profile,
                    own.workers(),
                    &live,
                    &mut direct,
                )
                .expect("fast draw succeeds");
                assert_eq!(direct.seed, seed, "entry seed restored by pick_drawn");
                let mut facts = made.bare(plain, seed).facts;
                let drawn = loaded.place_drawn(own, profile, &mut facts, now, false);
                assert_eq!(facts.seed, seed, "entry seed restored");
                assert_eq!(
                    drawn,
                    Ok((fast, LiftedVeto::None)),
                    "two_scorers={two_scorers} size={size} seed={seed}"
                );
                let mut whole = None;
                loaded.decide_bare_at(&made, plain, own, seed, now, &mut whole);
                let (bare, _) = whole.expect("the decision");
                let ordinary = picked(&bare.decision).and_then(|pick| {
                    let first = pick.targets.first().ok_or(Unplaced::NoWorkers)?;
                    Ok((*first, pick.trace.lifted))
                });
                assert_eq!(
                    drawn, ordinary,
                    "two_scorers={two_scorers} size={size} seed={seed}"
                );
            }
        }
    }
}
