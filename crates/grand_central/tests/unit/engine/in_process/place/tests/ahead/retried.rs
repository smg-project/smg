//! On the first ask, `PoolMembers::pick_retry` may answer an otherwise plain retry
//! without making the request. The attempt, tried IDs, route rule and a demand met
//! by the entire list need not prevent a pick.
//! With `not-tried`, the pick skips tried workers before checking the rule. It can
//! ask the rule up to `MAX_TARGETS` times. The call rechecks an accepted pick.
//! If the pick keeps nobody, the whole decision can reuse a tried worker when
//! no alternative remains. Sampling forces a whole decision for comparison.
//! Paired lists share addresses and therefore worker IDs. Ranges use (start, count).

use super::{super::target::Counted, *};
use crate::engine::in_process::single::tests::engines;

/// Only making the request reads this header. The view lists it but no stage reads it.
const SHOWN: &str = "x-shown";

fn shown(name: &str) -> PolicySpec {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = 1;
    document.view.headers = vec![SHOWN.to_owned()];
    document
}

fn ids_of(list: &[Arc<dyn Worker>]) -> Vec<WorkerId> {
    let id = |worker: &Arc<dyn Worker>| worker_id(worker.as_ref());
    list.iter().map(id).collect()
}

fn retry<'a>(
    lent: LentList<'a>,
    tried: &'a [WorkerId],
    shown: &'a Counted<'_>,
) -> PlaceRequest<'a> {
    PlaceRequest {
        attempt: 1,
        tried,
        headers: shown,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
    }
}

/// A host picker with passthrough order and no rotation. Only whole decisions record budgets.
#[derive(Debug)]
struct FirstKept {
    budgets: Budgets,
}

impl Lifecycle for FirstKept {
    fn hears(&self) -> EventSet {
        EventSet::NONE
    }
}

impl Picker for FirstKept {
    fn name(&self) -> &'static str {
        "first-kept"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn picks_alone(&self) -> bool {
        true
    }

    fn asks_every_worker(&self) -> bool {
        true
    }

    fn pick_alone(
        &self,
        pool: &PoolWord<'_>,
        keep: &mut dyn FnMut(usize) -> bool,
    ) -> Option<usize> {
        (0..pool.rows).find(|&at| keep(at))
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        self.budgets.lock().push(facts.budget_micros);
        push_drawn(candidates, kept, out);
    }
}

fn first_kept() -> (&'static InProcess, Budgets) {
    let budgets = Budgets::default();
    let told = Arc::clone(&budgets);
    let mut stages = StageRegistry::builtin();
    let added = stages.picker("first-kept", move || {
        Box::new(FirstKept {
            budgets: Arc::clone(&told),
        })
    });
    added.expect("a free name");
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    document.generation = 1;
    let profile = document.profiles.get_mut("random");
    profile.expect("the preset's profile").pick = "first-kept".into();
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = InProcess::new(spec.expect("the stages hold the picker"));
    (hosted(engine), budgets)
}

/// Round robin needs a whole decision to rotate the remaining set.
#[test]
fn a_document_says_whether_one_pick_may_answer_a_retry() {
    for (name, picks) in [
        ("passthrough", true),
        ("random", true),
        ("round_robin", false),
    ] {
        let engine = hosted(engine_of(&shown(name)));
        assert_eq!(engine.in_force().picks_retries, picks, "{name}");
    }
    let mut sampled = shown("passthrough");
    sampled.explain.sample = 1;
    let sampled = hosted(engine_of(&sampled));
    assert!(!sampled.in_force().picks_retries, "a sample kept");
    let (own, _) = first_kept();
    assert!(!own.in_force().picks_retries, "a host's own picker");
}

#[test]
fn a_plain_retry_is_picked_off_the_workers_it_tried() {
    let engine = hosted(engine_of(&shown("passthrough")));
    assert_eq!(first_under(engine), SingleFirst::Place);
    for size in [2_usize, 3, 8, 64] {
        let list = pool(size);
        let members = PublishedList::new(Arc::clone(&list));
        let ids = ids_of(&list);
        let picked = |tried: &[WorkerId]| {
            let shown = Counted::of(&[]);
            let placement = engine.place(&retry(members.lent(), tried, &shown));
            let placement = placement.expect("a placement");
            let read = shown.every.get();
            assert_eq!(read, 0, "{size} workers: no request is made");
            assert!(!placement.owes_events() && placement.decode.is_none());
            let named = (placement.profile, placement.routing_key);
            assert_eq!(named, ("passthrough", None), "{size} workers");
            place_in(&list, &placement)
        };
        assert_eq!(picked(&[]), 0, "{size} workers: nobody named");
        for behind in 1..size {
            let at = picked(&ids[..behind]);
            assert_eq!(at, behind, "{size} workers: the first {behind} tried");
        }
        let at = picked(&ids[size - 1..]);
        assert_eq!(at, 0, "{size} workers: the last worker tried");
        list[0].set_status(WorkerStatus::NotReady);
        assert_eq!(picked(&[]), 1, "{size} workers: the first not ready");
        assert_eq!(picked(&ids[..1]), 1, "{size} workers: and tried");
        if size > 2 {
            let at = picked(&ids[1..2]);
            assert_eq!(at, 2, "{size} workers: the second tried");
        }
    }
}

/// With all workers ready, passthrough takes the first untried worker or, if all
/// were tried, falls back to the first worker.
#[test]
fn the_places_picked_for_a_retry_are_the_places_its_decision_answers() {
    let picking = shown("passthrough");
    let mut making = shown("passthrough");
    making.explain.sample = 1;
    for size in [1_usize, 2, 3, 8, 64] {
        let runs = [
            (0, 0),
            (0, 1),
            (0, size.min(2)),
            (size / 2, 1),
            (size - 1, 1),
            (0, size - 1),
            (0, size),
        ];
        for out in [None, Some(0), Some(size / 2), Some(size - 1)] {
            let roads = [&picking, &making].map(|document| hosted(engine_of(document)));
            let lists = [pool(size), pool(size)];
            let members = lists.each_ref().map(|list| {
                if let Some(out) = out {
                    list[out].set_status(WorkerStatus::NotReady);
                }
                PublishedList::new(Arc::clone(list))
            });
            let ids = ids_of(&lists[0]);
            for (from, held) in runs {
                let what = format!("{size} workers, out {out:?}, tried {held} from {from}");
                let tried = &ids[from..from + held];
                let placed = [0, 1].map(|road| {
                    let shown = Counted::of(&[]);
                    let request = retry(members[road].lent(), tried, &shown);
                    let placement = roads[road].place(&request);
                    if road == 1 {
                        assert!(shown.every.get() > 0, "{what}: a sample's retry is made");
                    }
                    placement.map(|placement| place_in(&lists[road], &placement))
                });
                assert_eq!(placed[0], placed[1], "{what}");
                if out.is_none() {
                    let untried = (0..size).find(|at| !(from..from + held).contains(at));
                    assert_eq!(placed[0], Ok(untried.unwrap_or(0)), "{what}");
                }
            }
        }
    }
}

/// Like `random`, `best` draws when no stage orders the rows. With 64 ready workers,
/// hitting the one tried worker on all eight draws is unlikely enough to expect no fallback.
#[test]
fn a_drawn_retry_takes_every_worker_it_did_not_try_and_no_other() {
    for pick in ["random", "best"] {
        let mut document = shown("random");
        let profile = document.profiles.get_mut("random");
        profile.expect("the preset's profile").pick = pick.into();
        let engine = hosted(engine_of(&document));
        assert_eq!(first_under(engine), SingleFirst::Place, "{pick}");
        document.explain.sample = 1;
        let making = hosted(engine_of(&document));
        for size in [3_usize, 8, 64] {
            let out = size / 2;
            let left: BTreeSet<usize> = (1..size).filter(|&at| at != out).collect();
            for (road, made) in [(engine, false), (making, true)] {
                let list = pool(size);
                list[out].set_status(WorkerStatus::NotReady);
                let members = PublishedList::new(Arc::clone(&list));
                let tried = [worker_id(list[0].as_ref())];
                let mut drawn = BTreeSet::new();
                for _ in 0..40 * size {
                    let shown = Counted::of(&[]);
                    let placement = road.place(&retry(members.lent(), &tried, &shown));
                    let placement = placement.expect("a placement");
                    assert_eq!(placement.profile, "random", "{pick}");
                    drawn.insert(place_in(&list, &placement));
                }
                assert_eq!(drawn, left, "{pick}, {size} workers, made: {made}");
            }
        }

        let list = pool(64);
        let members = PublishedList::new(Arc::clone(&list));
        let tried = [worker_id(list[0].as_ref())];
        let mut read = 0;
        for _ in 0..256 {
            let shown = Counted::of(&[]);
            let placement = engine.place(&retry(members.lent(), &tried, &shown));
            let placement = placement.expect("a placement");
            assert_ne!(place_in(&list, &placement), 0, "{pick}: the worker tried");
            read += shown.every.get();
        }
        assert_eq!(read, 0, "{pick}: no request is made");
    }
}

#[test]
fn a_profile_that_lists_no_tried_filter_keeps_the_workers_tried() {
    let mut document = shown("passthrough");
    let profile = document.profiles.get_mut("passthrough");
    let profile = profile.expect("the preset's profile");
    profile
        .filter
        .retain(|filter| *filter != FilterSpec::Name("not-tried".to_owned()));
    let engine = hosted(engine_of(&document));
    assert_eq!(first_under(engine), SingleFirst::Place);
    document.explain.sample = 1;
    let making = hosted(engine_of(&document));
    for (road, made) in [(engine, false), (making, true)] {
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let tried = [worker_id(list[0].as_ref())];
        let shown = Counted::of(&[]);
        let placement = road.place(&retry(members.lent(), &tried, &shown));
        let placement = placement.expect("a placement");
        assert_eq!(place_in(&list, &placement), 0, "made: {made}");
        assert_eq!(shown.every.get() > 0, made, "its request");
    }
}

/// Scanning 256 tried workers is intended to outlast 1 µs. The fallback decision
/// still belongs to the first ask and gets the full budget.
#[test]
fn a_budget_sheds_no_decision_behind_a_retrys_pick() {
    let engine = hosted(engine_of(&shown("passthrough")));
    let list = pool(256);
    let members = PublishedList::new(Arc::clone(&list));
    let tried = ids_of(&list);
    let shown = Counted::of(&[]);
    let request = PlaceRequest {
        budget_micros: 1,
        ..retry(members.lent(), &tried, &shown)
    };
    let placement = engine.place(&request).expect("a placement");
    assert_eq!(place_in(&list, &placement), 0, "the list's first, again");
    assert!(shown.every.get() > 0, "the retry is made");
}

#[test]
fn a_retry_is_picked_among_the_workers_its_rule_takes() {
    let engine = hosted(engine_of(&shown("passthrough")));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let ids = ids_of(&list);
    let asked = Cell::new(0);
    let placed = |tried: &[WorkerId], takes: &[usize]| {
        asked.set(0);
        let admits = |worker: &dyn Worker| {
            asked.set(asked.get() + 1);
            let id = worker_id(worker);
            takes.iter().any(|&at| ids[at] == id)
        };
        let shown = Counted::of(&[]);
        let request = PlaceRequest {
            admits: Some(&admits),
            ..retry(members.lent(), tried, &shown)
        };
        let placement = engine.place(&request).expect("a placement");
        (place_in(&list, &placement), shown.every.get() > 0)
    };
    assert_eq!(placed(&ids[..1], &[0, 1, 2, 3]), (1, false));
    assert_eq!(asked.get(), 2, "at the pick, and of the pick once more");
    assert_eq!(placed(&ids[2..3], &[2, 3]), (3, false), "past two refused");
    assert_eq!(asked.get(), 4, "of three at the pick, and of the pick");
    assert_eq!(placed(&ids[2..3], &[2]), (2, true), "no other is left");
}

/// If the last allowed rule call also refuses, the whole decision takes over.
#[test]
fn a_retrys_pick_asks_its_rule_of_a_decisions_count_of_workers() {
    let engine = hosted(engine_of(&shown("passthrough")));
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let ids = ids_of(&list);
    let asked = Cell::new(0);
    for (takes, made) in [(4, false), (5, true)] {
        asked.set(0);
        let admits = |worker: &dyn Worker| {
            asked.set(asked.get() + 1);
            worker_id(worker) == ids[takes]
        };
        let shown = Counted::of(&[]);
        let request = PlaceRequest {
            admits: Some(&admits),
            ..retry(members.lent(), &ids[..1], &shown)
        };
        let placement = engine.place(&request).expect("a placement");
        assert_eq!(place_in(&list, &placement), takes, "the rule's worker");
        let read = shown.every.get() > 0;
        assert_eq!(read, made, "the rule's worker at {takes}: its request");
        if !made {
            let calls = MAX_TARGETS + 1;
            assert_eq!(asked.get(), calls, "four at the pick, and the pick");
        }
    }
}

/// A route rule's panic belongs to the caller, even during a pick. Propagate it
/// unchanged without counting an engine fault or continuing the retry.
#[test]
fn a_rule_that_panics_at_a_retrys_pick_reaches_its_caller() {
    let engine = hosted(engine_of(&shown("passthrough")));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let ids = ids_of(&list);
    let asked = Cell::new(0);
    let admits = |_: &dyn Worker| {
        asked.set(asked.get() + 1);
        assert_eq!(asked.get(), 0, "this rule panics");
        true
    };
    let shown = Counted::of(&[]);
    let request = PlaceRequest {
        admits: Some(&admits),
        ..retry(members.lent(), &ids[..1], &shown)
    };
    let faults = engine.faults();
    let placed = catch_unwind(AssertUnwindSafe(|| engine.place(&request).is_ok()));
    let panic = placed.expect_err("the rule's panic reaches the caller");
    let said = panic.downcast_ref::<String>().map(String::as_str);
    let own = said.is_some_and(|said| said.contains("this rule panics"));
    assert!(own, "the panic is the rule's own: {said:?}");
    assert_eq!(asked.get(), 1, "the rule is asked no more");
    assert_eq!(engine.faults(), faults, "no fault of the engine's");
    assert_eq!(shown.every.get(), 0, "no request is made behind it");
}

/// If the rule changes its answer, passthrough continues without checking tried IDs.
/// All tried IDs must precede this pick. Random draws have no such walk.
#[test]
fn a_ruled_retry_is_picked_in_order_behind_the_workers_it_tried() {
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let ids = ids_of(&list);
    // A worker of no place in the list: a longer list's last.
    let longer = pool(5);
    let apart = [worker_id(longer[4].as_ref())];
    let admits = |_: &dyn Worker| true;
    let placed = |engine: &'static InProcess,
                  members: &PublishedList,
                  list: &[Arc<dyn Worker>],
                  tried: &[WorkerId]| {
        let shown = Counted::of(&[]);
        let request = PlaceRequest {
            admits: Some(&admits),
            ..retry(members.lent(), tried, &shown)
        };
        let placement = engine.place(&request).expect("a placement");
        (place_in(list, &placement), shown.every.get() > 0)
    };
    let in_order = hosted(engine_of(&shown("passthrough")));
    let lands = |tried: &[WorkerId]| placed(in_order, &members, &list, tried);
    assert_eq!(lands(&ids[..2]), (2, false), "both tried ahead");
    assert_eq!(lands(&ids[2..3]), (0, true), "one tried behind");
    let around = [ids[0], ids[2]];
    assert_eq!(lands(&around), (1, true), "one ahead and one behind");
    assert_eq!(lands(&apart), (0, true), "one of no place in the list");
    let drawn = hosted(engine_of(&shown("random")));
    let short = pool(3);
    let lent = PublishedList::new(Arc::clone(&short));
    let last = [worker_id(short[2].as_ref())];
    let mut picked = 0;
    for _ in 0..64 {
        let (at, made) = placed(drawn, &lent, &short, &last);
        assert!(at < 2, "off the worker tried");
        picked += usize::from(!made);
    }
    assert!(picked > 0, "no drawn retry was picked ahead of its worker");
}

/// On recheck the rule may reject its first choice. A draw then needs a new decision
/// that still avoids tried workers while a sendable alternative remains.
#[test]
fn a_rule_that_turns_on_a_retrys_pick_hands_it_no_worker_it_tried() {
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let ids = ids_of(&list);
    let (first, turned) = (Cell::new(None), Cell::new(false));
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        let Some(refused) = first.get() else {
            first.set(Some(id));
            return true;
        };
        turned.set(turned.get() || refused == id);
        refused != id
    };
    let placed = |engine: &'static InProcess, tried: &[WorkerId]| {
        first.set(None);
        turned.set(false);
        let shown = Counted::of(&[]);
        let request = PlaceRequest {
            admits: Some(&admits),
            ..retry(members.lent(), tried, &shown)
        };
        let placement = engine.place(&request).expect("a placement");
        (place_in(&list, &placement), shown.every.get() > 0)
    };
    let in_order = hosted(engine_of(&shown("passthrough")));
    let behind = placed(in_order, &ids[..1]);
    assert_eq!(behind, (2, false), "asked on, behind the pick");
    assert!(turned.get(), "the rule refused the pick at the call's ask");
    let ahead = placed(in_order, &ids[1..2]);
    assert_eq!(ahead, (2, true), "past the worker tried behind the pick");
    let drawn = hosted(engine_of(&shown("random")));
    let mut turns = 0;
    for _ in 0..32 {
        let (at, made) = placed(drawn, &ids[1..2]);
        assert_ne!(at, 1, "the worker tried");
        // If all draws hit the tried worker, only the decision's target sees the rule.
        if turned.get() {
            let refused = first
                .get()
                .and_then(|id| ids.iter().position(|&at| at == id));
            assert_ne!(Some(at), refused, "the worker the rule refused");
            assert!(made, "the call decided again");
            turns += 1;
        }
    }
    assert!(turns > 0, "no pick was refused at the call's ask");
}

#[test]
fn the_places_picked_under_a_rule_are_the_places_its_decision_answers() {
    let picking = shown("passthrough");
    let mut making = shown("passthrough");
    making.explain.sample = 1;
    let roads = [&picking, &making].map(|document| hosted(engine_of(document)));
    for size in [2_usize, 3, 8, 64] {
        let lists = [pool(size), pool(size)];
        let members = lists
            .each_ref()
            .map(|list| PublishedList::new(Arc::clone(list)));
        let ids = ids_of(&lists[0]);
        let refused = [(0, 1), (size / 2, 1), (0, size.min(2)), (0, size - 1)];
        let tried = [(0, 0), (0, 1), (size - 1, 1)];
        for (out, wide) in refused {
            let admits = |worker: &dyn Worker| !ids[out..out + wide].contains(&worker_id(worker));
            for (from, held) in tried {
                let what =
                    format!("{size} workers, out {wide} from {out}, tried {held} from {from}");
                let placed = [0, 1].map(|road| {
                    let shown = Counted::of(&[]);
                    let request = PlaceRequest {
                        admits: Some(&admits),
                        ..retry(members[road].lent(), &ids[from..from + held], &shown)
                    };
                    let placement = roads[road].place(&request);
                    placement.map(|placement| place_in(&lists[road], &placement))
                });
                assert_eq!(placed[0], placed[1], "{what}");
                let taken = |at: &usize| !(out..out + wide).contains(at);
                let untried = |at: &usize| !(from..from + held).contains(at);
                if let Some(first) = (0..size).find(|at| taken(at) && untried(at)) {
                    assert_eq!(placed[0], Ok(first), "{what}");
                }
            }
        }
    }
}

/// A refusal allows another draw until the pick runs out of draws or rule calls.
/// Either limit leaves an unsuccessful pick to the whole decision.
#[test]
fn a_drawn_retry_is_drawn_among_the_workers_its_rule_takes() {
    let engine = hosted(engine_of(&shown("random")));
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let ids = ids_of(&list);
    let asked = Cell::new(0);
    let admits = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        worker_id(worker) != ids[1]
    };
    // More than two calls on a successful pick means the rule refused a draw.
    let (mut picked, mut passed) = (0, 0);
    for _ in 0..64 {
        asked.set(0);
        let shown = Counted::of(&[]);
        let request = PlaceRequest {
            admits: Some(&admits),
            ..retry(members.lent(), &ids[..1], &shown)
        };
        let placement = engine.place(&request).expect("a placement");
        assert_eq!(place_in(&list, &placement), 2, "the one worker left");
        if shown.every.get() == 0 {
            let calls: usize = asked.get();
            let bound = 2..=MAX_TARGETS + 1;
            assert!(bound.contains(&calls), "the rule's calls: {calls}");
            picked += 1;
            passed += usize::from(calls > 2);
        }
    }
    assert!(
        picked > 0 && passed > 0,
        "picked: {picked}, past a refused draw: {passed}"
    );
}

/// The retry stays on the first attempt's runtime. Unless the list records show all
/// workers match, a whole decision must restrict this retry to matching workers.
#[test]
fn a_retry_is_picked_where_every_worker_meets_its_demand() {
    let engine = hosted(engine_of(&shown("passthrough")));
    let demands = Demands {
        runtime: 7,
        ..Demands::default()
    };
    for (other, lands, made) in [(None, 1, false), (Some(1), 2, true)] {
        let list = pool(4);
        let members = PublishedList::with_facts(Arc::clone(&list), |worker| {
            let apart = other.is_some_and(|at: usize| Arc::ptr_eq(worker, &list[at]));
            let mut facts = FixedFacts::default();
            facts.demands.runtime = if apart { 9 } else { 7 };
            facts
        });
        let tried = [worker_id(list[0].as_ref())];
        let shown = Counted::of(&[]);
        let request = PlaceRequest {
            demands,
            ..retry(members.lent(), &tried, &shown)
        };
        let placement = engine.place(&request).expect("a placement");
        let what = format!("another runtime at {other:?}");
        assert_eq!(place_in(&list, &placement), lands, "{what}");
        assert_eq!(shown.every.get() > 0, made, "{what}: its request");
    }
}

/// On a ranked list, excluding a tried worker requires a whole decision because
/// the pick cannot identify its engine's other ranks. Naming nobody avoids that check.
#[test]
fn a_retry_over_an_engines_ranks_is_made_and_leaves_the_engine() {
    let engine = hosted(engine_of(&shown("passthrough")));
    let (list, _) = engines(&[2, 1, 1]);
    let members = PublishedList::new(Arc::clone(&list));
    let tried = [worker_id(list[0].as_ref())];
    let nobody: &[WorkerId] = &[];
    for (tried, lands, made) in [(&tried[..], 2, true), (nobody, 0, false)] {
        let shown = Counted::of(&[]);
        let placement = engine.place(&retry(members.lent(), tried, &shown));
        let placement = placement.expect("a placement");
        let at = place_in(&list, &placement);
        assert_eq!(at, lands, "{} tried", tried.len());
        let read = shown.every.get() > 0;
        assert_eq!(read, made, "{} tried: its request", tried.len());
    }
}

/// A host picker that can place a first attempt alone gives no guarantee that
/// its standalone retry pick would agree with its whole decision.
#[test]
fn a_retry_under_a_hosts_own_picker_is_its_whole_decisions() {
    let (engine, budgets) = first_kept();
    assert_eq!(first_under(engine), SingleFirst::Place);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let first = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    let placement = engine.place(&first).expect("a placement");
    assert_eq!(place_in(&list, &placement), 0, "the first kept");
    assert_eq!(budgets.lock().len(), 0, "a first attempt is one pick");
    let tried = [worker_id(list[0].as_ref())];
    let again = PlaceRequest {
        attempt: 1,
        tried: &tried,
        budget_micros: 1_000,
        ..PlaceRequest::of(MODEL, first.lists)
    };
    for made in 1..=3 {
        let placement = engine.place(&again).expect("a placement");
        assert_eq!(place_in(&list, &placement), 1, "past the worker tried");
        assert_eq!(*budgets.lock(), vec![1_000; made], "the whole budget");
    }
}
