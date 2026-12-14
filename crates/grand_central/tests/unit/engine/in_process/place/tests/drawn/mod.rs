//! The cases of a single request's place drawn ahead of the request's
//! maker ([`drawn_ahead`]): which documents have the call ask that draw
//! first, that the place is the one the decision over the request's bare
//! facts names first at one seed, over every kind of list, and which
//! requests are asked their decision as under any document. The cases of
//! a document that matches by a fact of the request stand apart
//! ([`by_request`]): there the draw is under the binding a request's own
//! facts find. So do the cases of a plain request that states a route's
//! rule ([`ruled`]): its place is drawn among the workers the rule takes.

use std::collections::BTreeSet;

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
};

mod by_request;
mod ruled;

/// The `power_of_two` preset as it stands, for a case to edit: its picker
/// draws two rows for every request, and its count of sends is all that
/// takes a word of a lease.
fn stock() -> PolicySpec {
    let mut document = PolicySpec::preset("power_of_two").expect("a built-in preset");
    document.generation = 1;
    document
}

/// What the document in force on `engine` has a single request over a list
/// asked first.
fn first_under(engine: &InProcess) -> SingleFirst {
    engine.in_force().single_first
}

/// A scorer that scores every row alike and does not say what it reads of
/// a request, so it is taken to read it. With `panics` its score panics,
/// and it says it reads nothing of a request.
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

/// A host's picker that draws first and says it reads nothing of a
/// request: it takes the rows kept in their order. What it reads of a row
/// the engine does not know, so its draw is asked of no row left unwritten.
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

/// The preset with [`Beside`] behind its own scorer: the count of sends
/// stands.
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

/// A document says once whether a single request's draw is asked first: its
/// picker's draw of two rows decides every single place it names, and a
/// count of sends is all that takes a word of a lease. Each test of that
/// word has a document it alone turns: another picker, a stage that reads
/// the request, a sample kept, a single place of another kind beside the
/// drawn one, and a source of a routing value.
#[test]
fn a_document_whose_every_single_place_is_drawn_asks_the_draw_first() {
    assert_eq!(first_under(&engine_of(&stock())), SingleFirst::Drawn);

    // A picker that draws none, one that draws one row, one that takes
    // turns and one that takes its host's order.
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

    // A host's picker that draws first and reads nothing of a request:
    // its draw is not the crate's draw of two rows.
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

    // `least-requests` says it reads no fact of a request. In the preset's
    // scorer's place the document is asked its decision: a plain request
    // is answered its place inside that decision, with no request made
    // (the bare road's case holds it). Beside the preset's scorer the draw
    // is asked first, as under the preset.
    let words = [&["least-requests"][..], &["least-load", "least-requests"]]
        .map(|scorers| first_under(&two_by(scorers)));
    assert_eq!(words, [SingleFirst::Decision, SingleFirst::Drawn]);
}

/// A profile is drawn because its filters test a worker's health as the
/// worker tests itself for routing: the draw's one read of a worker then
/// stands for the second read the whole road makes of each target. A
/// profile of either picker that draws two rows is asked its decision
/// where it leaves a test of health out, and under it no worker that is
/// not ready is placed, by its status or by its circuit. The picker that
/// compares two counts first is asked its decision with every filter too:
/// its count of requests in flight takes a lease's events.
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

/// How a worker of a list does not stand.
#[derive(Clone, Copy, Debug)]
enum Away {
    /// Over its overload threshold.
    Over,
    /// Not ready by its status.
    NotReady,
    /// Healthy, with its circuit breaker open.
    Tripped,
}

/// Every worker of a list of eight.
const EVERY: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

/// A list's size, how workers of it do not stand, and which.
type Listed = (usize, Away, &'static [usize]);

/// Holds the place drawn under `engine` over `list` to the first target of
/// the decision the same bare facts are given at one seed and instant, at
/// 64 seeds: a refusal is compared whole, by the shed's reason, the filter
/// that left nobody, its hint and its side. Answers the workers placed, by
/// their place in the list, and the filters the refusals were shed under.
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
        let target = loaded.place_drawn(own, profile, &mut facts, now);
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

/// [`held_over`] each list of `lists`. Where a worker of a list stands,
/// none that does not is placed, and where three stand the seeds reach
/// two of them. Answers the filters the refusals were shed under.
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

/// The engine of `document` with a load report a worker of a list of 64 and
/// its task running: a third of the workers report an empty queue, a third
/// a short one and a third a long one, so two rows tie or one is lighter.
/// The feed and the task come back, for the case to hold and to end.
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

/// The place a draw names is the first target of the decision the same
/// bare facts are given, at every seed and over every kind of list: the
/// draw is that decision's own, with no decision made, and where the draw
/// is not asked the decision itself names the place. No worker that is not
/// ready is placed, and none over its threshold beside one that stands. A
/// decision that names no worker has the place refuse as it does. The
/// workers report three loads by turns: two drawn rows tie, and the seed
/// orders them, or one is the lighter. The same holds with
/// `least-requests` beside the preset's scorer, over workers that hold
/// different counts in flight.
#[tokio::test(start_paused = true)]
async fn the_place_drawn_is_the_bare_decisions_first_target_at_one_seed() {
    // Lists that stand, from one worker up, at the size a decision asks
    // its own draw from and on either side of it, lists of which a worker
    // is overloaded, is not ready or has an open circuit, lists whose
    // every worker is overloaded, and a list the test of health empties.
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
    // The reports part the rows: of three workers the one with the long
    // queue is the lighter of no two.
    let (placed, _) = held_over(lifting, &pool(3));
    assert_eq!(placed.into_iter().collect::<Vec<_>>(), [0, 1]);
    // The overload veto lifts where it leaves nobody: a worker is placed.
    assert_eq!(held_to_its_decision(lifting, &lists), ["healthy"]);
    // Two engines of four ranks each: a list that holds ranks.
    let (ranks, _) = engines(&[4, 4]);
    let (placed, emptied) = held_over(lifting, &ranks);
    assert!(placed.len() > 2 && emptied.is_empty(), "{placed:?}");
    // Under a binding that sheds there, the veto's lists are refused too.
    let emptied = held_to_its_decision(shedding, &lists);
    assert_eq!(emptied, ["healthy", "not-overloaded"]);
    task.abort();
    task_too.abort();
    // The preset's scorer with `least-requests` beside it: the draw is asked
    // first there too. Each worker holds as many requests in flight as its
    // place in the list: two drawn rows are told apart, and the busiest
    // wins no draw.
    let list = pool(8);
    for (at, worker) in list.iter().enumerate() {
        (0..at).for_each(|_| worker.increment_load());
    }
    let both = hosted(two_by(&["least-load", "least-requests"]));
    let (placed, emptied) = held_over(both, &list);
    assert!(placed.len() > 2 && emptied.is_empty(), "{placed:?}");
    assert!(!placed.contains(&7), "{placed:?}");
}

/// The call places a plain request by that draw: a worker of its list that
/// is not over its threshold, under its profile's name, with the send owed
/// and counted once where it is said, over a list that stands and over one
/// of which a worker does not. No lease is issued on either.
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

/// A draw reads the load snapshot the engine's own task keeps, as the
/// decision of a request that lends none does: the one worker with a queue
/// is never the lighter of two rows. And the draws pay the reports they
/// looked up toward the list's conversion of them, as a decision's do.
#[tokio::test(start_paused = true)]
async fn a_draw_reads_the_loads_the_engines_task_keeps_and_pays_its_look_ups() {
    let engine = hosted(engine_of(&stock()));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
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
    // The task's first step takes the channel and keeps its snapshot.
    sleep(Duration::from_millis(1)).await;
    assert_eq!(engine.conversions(members.lent()), 0);
    let request = stated(&members, Prompt::NONE);
    for turn in 0..64 {
        let placement = engine.place(&request).expect("a placement");
        assert!(!Arc::ptr_eq(&placement.worker, &list[5]), "turn {turn}");
    }
    assert_eq!(engine.conversions(members.lent()), 1, "the look-ups paid");
    task.abort();
}

/// A plain request no worker can take is refused by the call as its
/// decision refuses it, by the shed's reason and the filter that left
/// nobody, and no lease takes an id.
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

/// A request of a model the document names no place for is asked as under
/// any document: the call declines it under the binding's name.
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

/// A request that states a rule of its route over a list under sixteen
/// workers, and one that is not plain, are asked their decision under such
/// a document as under any: the rule is asked, and a retry leaves the
/// workers it tried.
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

/// The draw runs under the engine's catch, as a decision does: a stage
/// that panics in it costs its request alone, and the fault is counted
/// once.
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
