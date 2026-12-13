//! The cases of a retry's place picked on its call's first ask, ahead of
//! the request's making (`PoolMembers::pick_retry`): that a retry which is plain but
//! for its attempt, the workers it tried, its route's rule and a demand
//! every worker of its list meets is picked with no request made, off
//! those workers and among the ones its rule takes, and that its places
//! are the ones its whole decision answers, under a rule too. And which
//! retries are made as before: one under a document that keeps a sample,
//! one whose pick keeps nobody, one whose rule refuses a decision's count
//! of workers, one whose demand a worker fails, one that names a worker it
//! tried over a list where an engine holds several workers, one that
//! states a rule under the picker that picks in a list's order with a
//! worker it tried behind its pick, and one under a host's own picker.
//! And that a rule which refuses at the call's ask the pick it took hands
//! the retry no worker it tried while another can be sent to.

use super::{super::target::Counted, *};
use crate::engine::in_process::single::tests::engines;

/// The header a view lists and no stage reads: a request that is made is
/// shown it, and a pick reads no header.
const SHOWN: &str = "x-shown";

/// The document of the preset `name` with [`SHOWN`] in its view.
fn shown(name: &str) -> PolicySpec {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = 1;
    document.view.headers = vec![SHOWN.to_owned()];
    document
}

/// The ids of `list`'s workers, in the list's order: what a retry names a
/// worker it tried by.
fn ids_of(list: &[Arc<dyn Worker>]) -> Vec<WorkerId> {
    let id = |worker: &Arc<dyn Worker>| worker_id(worker.as_ref());
    list.iter().map(id).collect()
}

/// A retry over `lent` that tried `tried`, with its headers read of
/// `shown`.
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

/// A host's own picker that places by itself in its list's order and takes
/// no turn: its pick alone names the first worker its caller's test keeps.
/// A whole decision of it names the workers the filters keep, in the
/// list's order, and notes the budget it was given.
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

    // A picker that places by itself refuses by no report.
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

/// The `random` preset with [`FirstKept`] in its pick's place, and the
/// budget each of its whole decisions was given.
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

/// A document says once whether one pick may answer a retry of it. It may
/// under the presets whose picker picks in its list's order or draws. It
/// may not under the rotation, whose retry turns the set it is left, under
/// a host's own picker, or where the document keeps a sample.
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

/// A retry that is plain but for its attempt and the workers it tried is
/// one pick under `passthrough`, as a first attempt is: no request is
/// made, so the header its document's view lists is never read. The pick
/// is the list's first worker that the retry did not try and that is
/// eligible. Over lists of 2, 3, 8 and 64 workers, a retry that tried the
/// first workers of its list lands behind them, and one that tried the
/// last lands on the first. A retry that states its number and names
/// nobody lands on the first too. A worker that is not ready is passed
/// over, tried or not. The placement names the profile's label and no
/// routing value, and owes nothing.
#[test]
fn a_plain_retry_is_picked_off_the_workers_it_tried() {
    let engine = hosted(engine_of(&shown("passthrough")));
    assert_eq!(first_under(engine), SingleFirst::Place);
    for size in [2_usize, 3, 8, 64] {
        let list = pool(size);
        let members = PublishedList::new(Arc::clone(&list));
        let ids = ids_of(&list);
        // Where a retry that tried `tried` lands, with no request made.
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

/// The places picked for a retry are the places its whole decision
/// answers. Two engines hold lists of the same workers under one
/// `passthrough` document, but that the second keeps a sample of its
/// decisions: the first picks a plain retry's place, and the second makes
/// each retry and decides it whole. A retry lands on the same worker under
/// either, or is shed the same: over lists of 1, 2, 3, 8 and 64 workers,
/// each with every worker ready and with one that is not, for a retry that
/// tried nobody, the first worker, the first two, one in the middle, the
/// last, all but the last and every worker.
///
/// Where every worker is ready the place is stated here too: the first
/// worker that the retry did not try, and the list's first where it tried
/// them all. That retry's pick keeps nobody, and its decision hands it a
/// worker it tried, under either document.
#[test]
fn the_places_picked_for_a_retry_are_the_places_its_decision_answers() {
    let picking = shown("passthrough");
    let mut making = shown("passthrough");
    making.explain.sample = 1;
    for size in [1_usize, 2, 3, 8, 64] {
        // Each run of the list's workers a retry tried: where it starts
        // and how many workers it holds.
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
            // The two lists hold workers of the same addresses, and so of
            // the same ids.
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

/// Under a picker that draws, a retry's pick is drawn among the workers
/// that pass and that it did not try, as its whole decision draws it:
/// under `random`, and under `best` where no stage orders the rows. Over
/// lists of 3, 8 and 64 workers one of which is not ready, the retries
/// that tried the first worker land on every other worker that is ready
/// and on no other: picked, and made under the same document with a
/// sample kept. A pick draws by its thread and a decision by a seed of its
/// own: the two keep one rule and no one order.
///
/// Over 64 ready workers no request is made of 256 such retries: eight
/// draws in a row land on the one worker tried once in a hundred million
/// million retries.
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

/// A profile that does not list `not-tried` keeps the workers a retry
/// tried, and so does its retry's pick. Under `passthrough` without that
/// filter a retry that tried the first worker of its list is picked on
/// that worker again, with no request made. Under the same document with a
/// sample kept the retry is made, and its decision names that worker too.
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

/// A retry whose pick keeps nobody is decided whole in the ask that asked
/// the pick, which is the call's first: a budget sheds no first decision.
/// A retry that tried every worker of a list of 256 has its pick ask each
/// of them and keep nobody, which takes longer than the one microsecond
/// the retry states. Its whole decision stands behind the pick in that
/// ask, with all of the budget, and hands the retry the list's first
/// worker again. Asked as the call's second decision, it would be shed
/// under `budget`.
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

/// A retry that states its route's rule is picked among the workers the
/// rule takes. Under `passthrough`, over 4 workers, a retry that tried the
/// first worker and whose rule takes every worker lands on the second, with
/// no request made: the rule is asked of that worker at the pick, and of
/// the pick once more.
///
/// A worker the rule refuses is passed, as one the retry tried is. A retry
/// that tried the third worker, under a rule that takes the third and the
/// fourth alone, lands on the fourth with no request made. The rule was
/// asked of the first, the second and the fourth worker at the pick, and
/// of the fourth once more: of the worker tried it was not asked.
///
/// Where the rule takes the worker tried alone, the pick keeps nobody: the
/// retry is made, and its decision among the rule's workers hands it that
/// worker again, since no other is left.
#[test]
fn a_retry_is_picked_among_the_workers_its_rule_takes() {
    let engine = hosted(engine_of(&shown("passthrough")));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let ids = ids_of(&list);
    let asked = Cell::new(0);
    // Where a retry that tried `tried` lands under a rule that takes the
    // workers at `takes`, and whether its request was made.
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

/// A retry's pick asks its rule of as many workers as a decision names
/// targets, and of no more. Under `passthrough`, over 8 workers, a retry
/// tried the first. Under a rule that takes the fifth worker alone, the
/// pick asks it of the second, the third and the fourth, which it refuses,
/// and of the fifth: the retry lands there with no request made, and the
/// rule was asked of its pick once more. Under a rule that takes the sixth
/// alone, the pick's four calls are all refused and it keeps nobody: the
/// retry is made, and the workers the rule takes are found as before.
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

/// A rule that panics at a retry's pick reaches the retry's caller, as one
/// that panics at a first attempt's pick does: the caller is handed the
/// rule's own panic, by its words. The engine counts no fault of its own,
/// the rule is asked no more, and no request is made behind the panic.
/// Under `passthrough`, over 4 workers, a retry that tried the first
/// worker has its rule asked of the second, where the rule panics.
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

/// Under the picker that picks in a list's order, a retry that states a
/// rule is picked only where each worker it tried stands ahead of the
/// pick: the call asks a rule that refuses the pick on of the list behind
/// it, and that walk leaves no worker out. Under `passthrough`, over 4
/// workers and a rule that takes them all, a retry that tried the first
/// two lands on the third with no request made. One that tried the third
/// would be picked at the first, ahead of the worker it tried: it is made,
/// and its decision names the first worker. So is one that tried the first
/// and the third, which lands on the second, and one that names a worker
/// its list does not hold.
///
/// A picker that draws is asked on of no list, so its retry is picked
/// wherever the worker it tried stands: under `random`, over 3 workers, a
/// retry that tried the last is picked with no request made, ahead of it.
#[test]
fn a_ruled_retry_is_picked_in_order_behind_the_workers_it_tried() {
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let ids = ids_of(&list);
    // A worker of no place in the list: a longer list's last.
    let longer = pool(5);
    let apart = [worker_id(longer[4].as_ref())];
    let admits = |_: &dyn Worker| true;
    // Where a retry over `list`, published as `members`, that tried `tried`
    // lands under `engine` and the rule, and whether its request was made.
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

/// A rule may refuse at the call's ask the worker it took at a retry's
/// pick, and the retry is then handed no worker it tried while another
/// can be sent to. The rule here takes every worker but the first it is
/// asked of, which it refuses from its second call on: a retry's pick is
/// taken at the pick and refused at the call's ask.
///
/// Under `passthrough` the call asks such a rule on of the list behind the
/// pick. Over 3 workers, a retry that tried the first is picked at the
/// second, behind the worker it tried: the rule refuses that pick at the
/// call's ask, and the walk hands the third, with no request made. A
/// retry that tried the second worker would be picked at the first, ahead
/// of it, so it is made: its decision passes the first, which the rule now
/// refuses, and the second it tried, and hands the third.
///
/// Under `random` the call decides again behind such a pick, off the
/// workers tried: a retry that tried the second of 3 workers lands on the
/// one of the other two that its rule did not refuse, by a decision.
#[test]
fn a_rule_that_turns_on_a_retrys_pick_hands_it_no_worker_it_tried() {
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let ids = ids_of(&list);
    // The first worker the rule was asked of, and whether it refused it.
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
    // Where a retry that tried `tried` lands under `engine` and a rule
    // that was asked of nobody yet, and whether its request was made.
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
        // A retry all of whose draws land on the worker it tried is made
        // at once: its rule is asked of its decision's target alone.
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

/// The places picked for a retry under its route's rule are the places its
/// whole decision answers there. Two engines hold lists of the same
/// workers under one `passthrough` document, but that the second keeps a
/// sample of its decisions and so makes each retry. Over lists of 2, 3, 8
/// and 64 workers, under a rule that refuses the first worker, one in the
/// middle, the first two or all but the last, a retry that tried nobody,
/// the first worker or the last lands on the same worker under either, or
/// is shed the same. Where the rule takes a worker the retry did not try,
/// that is the first such worker of the list's order.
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
        // The two lists hold workers of the same addresses, and so of the
        // same ids.
        let ids = ids_of(&lists[0]);
        // Each run of the list's workers a rule refuses, and each a retry
        // tried: where it starts and how many workers it holds.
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

/// Under a picker that draws, a retry's pick is drawn among the workers
/// its rule takes: a draw that lands on a worker the rule refuses is drawn
/// again, as one that lands on a worker tried is. Under `random`, over
/// three workers, a retry tried the first, and its rule refuses the
/// second. Every retry lands on the third. One picked with no request made
/// had its rule asked of each draw that landed on the second worker or the
/// third, of four at the most, and of its pick once more. A retry whose
/// draws keep nobody, or whose rule refused four of them, is made, and its
/// decision names the third worker too.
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
    // The retries picked with no request made, and those of them whose
    // rule refused a draw.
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

/// A retry that states a hard demand is picked where every worker of its
/// list meets the demand, by the list's own entry. A retry stays on the
/// runtime its first attempt's worker registered, and a list of one
/// runtime holds no other worker. Under `passthrough`, over 4 workers that
/// each state one runtime, a retry that demands that runtime and tried the
/// first worker lands on the second, with no request made.
///
/// Where a worker of the list states another runtime, the retry is made
/// and decided whole, held to the workers that meet its demand: over a
/// list whose second worker states another runtime it lands on the third.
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

/// Over a list where an engine holds several workers, a retry that names
/// a worker it tried is made and decided whole: there the worker names
/// every worker of its engine, and a pick reads no engine. Under
/// `passthrough`, over an engine of two ranks and two workers that stand
/// alone, a retry that tried the first rank lands past the second rank,
/// on the first worker that stands alone, and its request is made. A
/// retry that names nobody is picked over the same list: on its first
/// worker, with no request made.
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

/// A host's own picker that places by itself is asked for its `pick` at a
/// retry, as before: no word it says of itself tells that its pick over
/// the workers a test keeps is the one its whole decision names. Under one
/// that picks in its list's order and takes no turn, a first attempt is
/// one pick and counts no whole decision. Each retry counts one, which is
/// given all of the budget the retry states, and lands past the worker it
/// tried.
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
