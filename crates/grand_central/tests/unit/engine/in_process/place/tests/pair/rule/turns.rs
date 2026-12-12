//! The cases of a pair's rule under a picker that takes turns: the rule is
//! asked of the pair's two lists ahead of the call's first decision
//! ([`Ahead`]), and that decision is held to the workers the rule takes on
//! each list it refuses a worker of.
//!
//! The gateway's classic pair selection narrows each list by the route's
//! filter ahead of its policy, and its round robin turns the rotation of
//! the candidates that are left, a list at a time (`pair_pass` in
//! `model_gateway/src/routers/common/placement.rs`,
//! `model_gateway/src/policies/round_robin.rs`). Run over three prefills
//! and three decodes that all pair, with the first worker of one list
//! refused, 600 ruled pairs went 300 and 300 on that list and 200, 200 and
//! 200 on the other. Run 600 times with two pairs of no rule ahead of each
//! ruled one, the first went 400, 400 and 400 on the refused worker's list
//! and the ruled ones 300 and 300. On the other list the first went to two
//! workers 600 times each, and the ruled ones to the third.

use super::*;
use crate::document::spec::{Bounds, ProfileNames};

/// A fresh engine under the stock pair document of round robin on both
/// sides.
pub(super) fn turning() -> &'static InProcess {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    hosted(engine_of(&document))
}

/// [`turning`] with [`InOrder`] in the place of the pick of the profile
/// `side`: a picker that keeps no order, beside one that takes turns. With
/// it, what that picker heard of its leases.
pub(super) fn turning_beside_in_order(side: &str) -> (&'static InProcess, HeardBy) {
    let heard = HeardBy::default();
    let kept = Arc::clone(&heard);
    let mut stages = StageRegistry::builtin();
    let added = stages.picker("in-order", move || {
        let own = Heard::default();
        kept.lock().push(Arc::clone(&own));
        Box::new(InOrder {
            heard: own,
            budgets: Budgets::default(),
            panics: false,
        })
    });
    added.expect("a free name");
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    let profile = document.profiles.get_mut(side);
    profile.expect("the side's profile").pick = "in-order".into();
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = hosted(InProcess::new(spec.expect("the stages hold the picker")));
    (engine, heard)
}

/// The places in its two lists one pair of `engine` is placed on over
/// `lists`, under `admits`, its route's rule, where it states one.
pub(super) fn placed_by(
    engine: &'static InProcess,
    lists: &Lists,
    admits: Option<WorkerRule<'_>>,
) -> [usize; 2] {
    let classes = lists.every();
    let request = PlaceRequest {
        admits,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let placement = engine.place(&request).expect("a placement");
    let (prefill, decode) = lists.places(&placement);
    [prefill, decode]
}

/// [`placed_by`] for a pair with no rule, or for one whose route's rule
/// refuses the worker `refused` and no other.
fn placed_under(
    engine: &'static InProcess,
    lists: &Lists,
    refused: Option<WorkerId>,
) -> [usize; 2] {
    let admits = |worker: &dyn Worker| Some(worker_id(worker)) != refused;
    let rule: Option<WorkerRule<'_>> = refused.is_some().then_some(&admits);
    placed_by(engine, lists, rule)
}

/// The id of the worker at `place` of a list of `lists`: the prefills'
/// (`0`) or the decodes' (`1`).
pub(super) fn id_at(lists: &Lists, list: usize, place: usize) -> WorkerId {
    if list == 0 {
        lists.prefill_id(place)
    } else {
        lists.decode_id(place)
    }
}

/// The calls of its rule a pair placed at `at` pays under the hold, over
/// lists of `workers` a side: each prefill in the list's order, each
/// decode in the list's order, then the two workers of the pick.
pub(super) fn calls_of(lists: &Lists, workers: usize, at: [usize; 2]) -> Vec<WorkerId> {
    let prefills = (0..workers).map(|place| (0, place));
    let decodes = (0..workers).map(|place| (1, place));
    let asked = prefills.chain(decodes).chain([(0, at[0]), (1, at[1])]);
    asked
        .map(|(list, place)| id_at(lists, list, place))
        .collect()
}

/// Under a rotation, a pair that states a route's rule takes its turn on
/// each list among the workers the rule takes there. Over three prefills
/// and three decodes that all pair, whichever worker of either list the
/// rule refuses: six such pairs in a row go to that list's two others turn
/// about and to the other list's three in its order. 600 more go 300 and
/// 300 on the first list and 200, 200 and 200 on the second.
#[test]
fn a_ruled_pairs_turn_goes_among_the_workers_its_rule_takes() {
    for list in 0..2 {
        for refused in 0..3 {
            let engine = turning();
            let lists = Lists::of(3, 3);
            let rule = Some(id_at(&lists, list, refused));
            let placed = || placed_under(engine, &lists, rule);
            let case = format!("list {list}, {refused} refused");
            holds_the_turn_among_the_rules_workers(&case, list, refused, placed);
        }
    }
}

/// A pair that states a route's rule takes no turn of the list its rule
/// refuses a worker of: the pairs with no rule keep that list's turns to
/// themselves. On the other list it takes the turn a pair with no rule
/// takes. Over three prefills and three decodes, whichever worker of
/// either list the rule refuses, 600 times two pairs with no rule and one
/// ruled pair: on the refused worker's list the first go 400, 400 and 400
/// and the ruled ones 300 and 300. On the other list the two kinds turn
/// one rotation between them: the ruled ones take one worker 600 times,
/// and the first the two others 600 times each.
#[test]
fn a_ruled_pair_takes_no_turn_of_the_list_its_rule_narrows() {
    for list in 0..2 {
        for refused in 0..3 {
            let engine = turning();
            let lists = Lists::of(3, 3);
            let rule = id_at(&lists, list, refused);
            let placed = |ruled: bool| placed_under(engine, &lists, ruled.then_some(rule));
            let case = format!("list {list}, {refused} refused");
            holds_no_turn_of_the_narrowed_list(&case, list, refused, placed);
        }
    }
}

/// A rule that takes every worker narrows neither list: its pair takes
/// each list's turn, as a pair with no rule does. Six such pairs over
/// three prefills and three decodes go to each list's workers in its
/// order, twice round. Each pays eight calls of its rule: the prefills in
/// their order, the decodes in theirs, then the pick's two workers.
#[test]
fn a_pairs_rule_that_takes_every_worker_takes_each_lists_turn() {
    let engine = turning();
    let lists = Lists::of(3, 3);
    let asked = RefCell::new(Vec::new());
    let everyone = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        true
    };
    let six: Vec<[usize; 2]> = (0..6)
        .map(|_| placed_by(engine, &lists, Some(&everyone)))
        .collect();
    let in_turn: Vec<[usize; 2]> = (0..6)
        .map(|turn| [(six[0][0] + turn) % 3, (six[0][1] + turn) % 3])
        .collect();
    assert_eq!(six, in_turn);
    let calls: Vec<WorkerId> = six.iter().flat_map(|&at| calls_of(&lists, 3, at)).collect();
    assert_eq!(*asked.borrow(), calls, "the two lists, then the pick");
}

/// The hold asks the rule of each worker of the two lists once, the
/// prefills' first and each list in its order, ahead of the decision, and
/// keeps every place the rule takes on each: those ahead of the first
/// worker it refuses and those behind it. Over four prefills and four
/// decodes with the second and the third of each refused, every pair goes
/// to the first or the fourth of each list, turn about, and pays ten calls
/// of its rule: the eight workers, then the pick's two.
#[test]
fn the_hold_ahead_asks_each_list_once_and_keeps_each_place_the_rule_takes() {
    let engine = turning();
    let lists = Lists::of(4, 4);
    let refused = [(0, 1), (0, 2), (1, 1), (1, 2)].map(|(list, place)| id_at(&lists, list, place));
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        !refused.contains(&worker_id(worker))
    };
    let six: Vec<[usize; 2]> = (0..6)
        .map(|_| placed_by(engine, &lists, Some(&admits)))
        .collect();
    for list in 0..2 {
        let turns: Vec<usize> = six.iter().map(|at| at[list]).collect();
        let (one, other) = (turns[0], turns[1]);
        assert!(
            [one, other] == [0, 3] || [one, other] == [3, 0],
            "list {list}: {turns:?}"
        );
        let about = [one, other, one, other, one, other];
        assert_eq!(turns, about, "list {list}");
    }
    let calls: Vec<WorkerId> = six.iter().flat_map(|&at| calls_of(&lists, 4, at)).collect();
    assert_eq!(*asked.borrow(), calls, "the two lists, then the pick");
}

/// The hold stands where either of a pair's two pickers takes turns. Under
/// a prefill picker that keeps no order and a rotation of the decodes, a
/// rule that refuses the first of three decodes sends six pairs to the two
/// others turn about. Under a rotation of the prefills and a decode picker
/// that keeps no order, a rule that takes the last of nine decodes alone
/// sends six pairs to that decode and to the three prefills in their
/// order: each takes one turn of the prefills, where a first decision
/// that names four other decodes would take a second.
#[test]
fn a_pair_is_held_ahead_where_either_picker_takes_turns() {
    let (engine, _) = turning_beside_in_order("prefill");
    let lists = Lists::of(3, 3);
    let rule = Some(lists.decode_id(0));
    let six: Vec<usize> = (0..6)
        .map(|_| placed_under(engine, &lists, rule)[1])
        .collect();
    let (one, other) = (six[0], six[1]);
    assert!(one != 0 && other != 0 && one != other, "{six:?}");
    assert_eq!(six, [one, other, one, other, one, other]);

    let (engine, _) = turning_beside_in_order("decode");
    let lists = Lists::of(3, 9);
    let last = lists.decode_id(8);
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        id == last || (0..3).any(|place| lists.prefill_id(place) == id)
    };
    let six: Vec<[usize; 2]> = (0..6)
        .map(|_| placed_by(engine, &lists, Some(&admits)))
        .collect();
    let in_turn: Vec<[usize; 2]> = (0..6).map(|turn| [(six[0][0] + turn) % 3, 8]).collect();
    assert_eq!(six, in_turn);
}

/// The hold reads the pair's own two profiles, where the call's opening
/// reads the document's mark alone
/// ([`Engine::some_hold_a_pair`](crate::engine::framework::Engine::some_hold_a_pair)).
/// Under a document one of whose pickers takes turns, a pair whose
/// binding's two profiles hold no pair is not held ahead. A rule that takes
/// every worker of three prefills and three decodes is asked of the pick's
/// two workers alone, where a hold would ask it of the six first.
#[test]
fn a_pair_is_not_held_ahead_where_another_profiles_picker_takes_turns() {
    let mut document = PolicySpec::pair_presets("power_of_two", "power_of_two").expect("presets");
    document.generation = 1;
    let mut lent = PolicySpec::preset("round_robin").expect("a built-in preset");
    let unbound = lent.profiles.remove("round_robin");
    let unbound = unbound.expect("the preset's profile");
    document.profiles.insert("unbound".into(), unbound);
    let engine = hosted(engine_of(&document));
    let marked = engine.spec().engine().some_hold_a_pair();
    assert!(marked, "the unbound profile's picker takes turns");
    let lists = Lists::of(3, 3);
    let asked = Cell::new(0);
    let every = |_: &dyn Worker| {
        asked.set(asked.get() + 1);
        true
    };
    placed_by(engine, &lists, Some(&every));
    assert_eq!(asked.get(), 2, "the pick's two workers");
}

/// The workers a rule takes of the two lists may not pair with one
/// another. Two prefills and two decodes pair one to one, and the rule
/// refuses the second prefill and the first decode: it takes a worker of
/// each list, and those two do not pair. The hold keeps both lists, so the
/// call's first decision is made among those two workers and places no
/// pair. The call answers what it answers under a document none of whose
/// profiles holds a pair, where the same decision is its second: no
/// endpoint, for the decode's side. The gateway's own pair selection
/// narrows both lists by the route's filter first, and has no worker for
/// the decode's role there.
#[test]
fn a_rule_whose_workers_of_the_two_lists_do_not_pair_is_answered_as_under_no_order() {
    let answered = |engine: &'static InProcess| {
        let lists = Lists::of(2, 2);
        let classes = PartnerClasses::number(2, [&[0][..], &[1][..]]);
        let refused = [lists.prefill_id(1), lists.decode_id(0)];
        let admits = |worker: &dyn Worker| !refused.contains(&worker_id(worker));
        let request = PlaceRequest {
            admits: Some(&admits),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let placed = engine.place(&request);
        placed.map(|placement| lists.places(&placement))
    };
    let mut whole = PolicySpec::pair_presets("power_of_two", "power_of_two").expect("presets");
    whole.generation = 1;
    let held = answered(turning());
    assert_eq!(held, answered(hosted(engine_of(&whole))));
    let Err(Unplaced::Shed { reason, side, .. }) = held else {
        panic!("a shed, and not {held:?}");
    };
    let said = (reason, side);
    assert_eq!(said, (ShedReason::NoEndpoints, Some(PairSide::Decode)));
}

/// A pair whose rule takes no worker of a list is answered as it was
/// before the hold stood: the hold keeps nothing, the call's first
/// decision is made over the lists as they stand, and the request is shed
/// with no endpoint, under the rule's name. The rule is asked of the
/// prefills once more than before, ahead of that decision, and of the
/// decodes too where it takes a prefill.
#[test]
fn a_pairs_rule_that_takes_no_worker_of_a_list_is_answered_behind_a_decision() {
    for (list, calls) in [(0, 12), (1, 18)] {
        let engine = turning();
        let lists = Lists::of(3, 3);
        let classes = lists.every();
        let asked = Cell::new(0);
        let none_of_it = |worker: &dyn Worker| {
            asked.set(asked.get() + 1);
            let id = worker_id(worker);
            (0..3).all(|place| id_at(&lists, list, place) != id)
        };
        let request = PlaceRequest {
            admits: Some(&none_of_it),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let shed = Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by: "admits",
            retry_after_secs: 1,
            side: None,
        };
        assert_eq!(engine.place(&request).err(), Some(shed), "list {list}");
        assert_eq!(asked.get(), calls, "list {list}: the rule's calls");
    }
}

/// A held first decision none of whose workers is ready is answered as
/// the call answered it before the hold stood: by the decision held to the
/// rule's workers, which names the filter that left nobody. Over three
/// prefills of which the rule refuses the first and the two others are not
/// ready, the request is shed with no endpoint for the prefill side.
#[test]
fn a_held_pair_whose_rules_workers_are_not_ready_is_answered_by_the_decision() {
    let engine = turning();
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    lists.prefills[1].set_status(WorkerStatus::NotReady);
    lists.prefills[2].set_status(WorkerStatus::NotReady);
    let refused = lists.prefill_id(0);
    let admits = |worker: &dyn Worker| worker_id(worker) != refused;
    let request = PlaceRequest {
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let answer = engine.place(&request).err();
    let shed = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "healthy",
        retry_after_secs: 1,
        side: Some(PairSide::Prefill),
    };
    assert_eq!(answer, Some(shed));
}

/// A rule that panics in the hold reaches its caller and leaves no lease
/// behind: the hold stands ahead of the call's first decision, so no pick
/// was issued. Under a rotation of the prefills and a decode picker that
/// hears its leases, the rule panics at the first prefill it is asked of,
/// and that picker heard nothing.
#[test]
fn a_pairs_rule_that_panics_in_the_hold_reaches_its_caller_and_leaves_no_lease() {
    let (engine, heard) = turning_beside_in_order("decode");
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    let asked = Cell::new(0);
    let panics = |_: &dyn Worker| -> bool {
        asked.set(asked.get() + 1);
        panic!("this rule panics")
    };
    let request = PlaceRequest {
        admits: Some(&panics),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let placed = catch_unwind(AssertUnwindSafe(|| engine.place(&request).is_ok()));
    assert!(placed.is_err(), "the rule's panic reaches the caller");
    assert_eq!(asked.get(), 1, "the first prefill, ahead of any decision");
    assert!(said(&heard).is_empty(), "no decision was issued");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// A pair whose rule takes no worker of a list takes no turn of either
/// list. Its call's first decision is made with every place of both lists
/// stated and under the word, so its picks turn a rotation of such
/// requests' own. A decision behind it is held to the rule's workers and
/// says no word: behind a rule that takes every prefill and no decode it
/// is lent no decode, and takes no turn of the prefills. Run 600 times,
/// two pairs with no rule and then one whose rule takes no prefill, or no
/// decode: the pairs with no rule share each list evenly. Over three
/// prefills and three decodes they go 400, 400 and 400, and over twelve
/// and twelve 100 to each. Before the word stood they went to two workers
/// of every three, and never to the third.
///
/// The gateway's own pair selection asks no policy for such a request. Run
/// through it on main `943e7a38d`, the pairs with no rule go 400, 400 and
/// 400 on each list.
#[test]
fn a_pair_whose_rule_takes_no_worker_of_a_list_takes_no_turn_of_either() {
    for workers in [3, 12] {
        for list in 0..2 {
            let engine = turning();
            let lists = Lists::of(workers, workers);
            let classes = lists.every();
            let none_of_it = |worker: &dyn Worker| {
                let id = worker_id(worker);
                (0..workers).all(|place| id_at(&lists, list, place) != id)
            };
            let mut shares = [vec![0_usize; workers], vec![0_usize; workers]];
            for _ in 0..600 {
                for _ in 0..2 {
                    let [prefill, decode] = placed_by(engine, &lists, None);
                    shares[0][prefill] += 1;
                    shares[1][decode] += 1;
                }
                let request = PlaceRequest {
                    admits: Some(&none_of_it),
                    ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
                };
                let placed = engine.place(&request);
                assert!(placed.is_err(), "{workers} a list, list {list}");
            }
            let even = vec![1200 / workers; workers];
            for (at, side) in shares.iter().enumerate() {
                assert_eq!(*side, even, "{workers} a list, list {list}, side {at}");
            }
        }
    }
}

/// The prefills six pairs held to the last two of three prefills are
/// placed on, `before` of them ahead of `between` and the others behind
/// it: the pairs' rule refuses the first prefill.
fn held_around(
    engine: &'static InProcess,
    lists: &Lists,
    before: usize,
    between: impl FnOnce(),
) -> Vec<usize> {
    let first = Some(lists.prefill_id(0));
    let held = || placed_under(engine, lists, first)[0];
    let mut six: Vec<usize> = (0..before).map(|_| held()).collect();
    between();
    six.extend((before..6).map(|_| held()));
    six
}

/// Whether `turns` go to two prefills turn about, neither of them the
/// first.
pub(in super::super) fn turn_about(turns: &[usize]) -> bool {
    let (one, other) = (turns[0], turns[1]);
    let about = |turn: usize| if turn.is_multiple_of(2) { one } else { other };
    one != 0
        && other != 0
        && one != other
        && (0..turns.len()).all(|turn| turns[turn] == about(turn))
}

/// What `case` answers, run on a thread of its own: a thread's scratch
/// holds what its last call left there, so a case of what a call leaves
/// behind starts on a thread no call has been made on. A panic of the
/// case is handed on as it is.
pub(in super::super) fn on_a_thread_of_its_own<T: Send>(case: impl FnOnce() -> T + Send) -> T {
    match thread::scope(|scope| scope.spawn(case).join()) {
        Ok(answer) => answer,
        Err(panic) => resume_unwind(panic),
    }
}

/// The word that a decision's picks take no turn of a list stands for the
/// one decision it is said for and for no other. A pair held to two of
/// three prefills by its rule takes those two turn about. With a pair
/// whose rule takes no prefill decided on the same thread between two of
/// them, six such pairs go turn about still: behind one of them and behind
/// two, each round on a thread of its own. A word left standing moves the pairs behind it to
/// another rotation, whose start falls on one of the two prefills: one of
/// the two rounds then breaks its order. On one thread the second round
/// would run under the word the first left, whole, and break nothing.
#[test]
fn a_held_pair_behind_a_pair_nobody_can_take_takes_its_own_turn() {
    for before in [1, 2] {
        let six = on_a_thread_of_its_own(|| {
            let engine = turning();
            let lists = Lists::of(3, 3);
            let classes = lists.every();
            let no_prefill = |worker: &dyn Worker| {
                let id = worker_id(worker);
                (0..3).all(|place| lists.prefill_id(place) != id)
            };
            held_around(engine, &lists, before, || {
                let nobody = PlaceRequest {
                    admits: Some(&no_prefill),
                    ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
                };
                assert!(engine.place(&nobody).is_err(), "nobody takes it");
            })
        });
        assert!(turn_about(&six), "{before} ahead: {six:?}");
    }
}

/// A picker that names every worker the filters keep, in the list's order,
/// and panics while its cue stands.
#[derive(Debug)]
struct PanicsOnCue(Arc<atomic::AtomicBool>);

impl Lifecycle for PanicsOnCue {}

impl Picker for PanicsOnCue {
    fn name(&self) -> &'static str {
        "panics-on-cue"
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
        assert!(
            !self.0.load(atomic::Ordering::Relaxed),
            "this picker panics"
        );
        push_drawn(candidates, kept, out);
    }
}

/// [`turning`] with [`PanicsOnCue`] in the place of the decode profile's
/// pick, under `cue`.
fn turning_beside_a_panic(cue: &Arc<atomic::AtomicBool>) -> &'static InProcess {
    let cue = Arc::clone(cue);
    let mut stages = StageRegistry::builtin();
    let added = stages.picker("panics-on-cue", move || {
        Box::new(PanicsOnCue(Arc::clone(&cue)))
    });
    added.expect("a free name");
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    let profile = document.profiles.get_mut("decode");
    profile.expect("the side's profile").pick = "panics-on-cue".into();
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    hosted(InProcess::new(spec.expect("the stages hold the picker")))
}

/// The word does not outlive a decision that panics. Under a rotation of
/// the prefills and a decode picker of its host's, a pair whose rule takes
/// no decode is decided under the word, and its decision panics at the
/// decode's pick: the engine's catch refuses the request. Six pairs held
/// to two of three prefills, one or two of them ahead of that request and
/// the others behind it, go to the two turn about still. Each round runs
/// on a thread of its own, as the rounds of a word left behind a decision
/// that ends do
/// ([`a_held_pair_behind_a_pair_nobody_can_take_takes_its_own_turn`]).
#[test]
fn a_decision_that_panics_under_the_word_leaves_none_behind() {
    for before in [1, 2] {
        let (six, faults) = on_a_thread_of_its_own(|| {
            let cue = Arc::new(atomic::AtomicBool::new(false));
            let engine = turning_beside_a_panic(&cue);
            let lists = Lists::of(3, 3);
            let classes = lists.every();
            let no_decode = |worker: &dyn Worker| {
                let id = worker_id(worker);
                (0..3).all(|place| lists.decode_id(place) != id)
            };
            let six = held_around(engine, &lists, before, || {
                let nobody = PlaceRequest {
                    admits: Some(&no_decode),
                    ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
                };
                cue.store(true, atomic::Ordering::Relaxed);
                let refused = engine.place(&nobody).err();
                cue.store(false, atomic::Ordering::Relaxed);
                let faulted = Unplaced::Refused(DecisionRefused::Faulted);
                assert_eq!(refused, Some(faulted), "{before} ahead");
            });
            (six, engine.faults())
        });
        assert!(turn_about(&six), "{before} ahead: {six:?}");
        assert_eq!(faults, 1, "the one decision that panicked");
    }
}

/// A request the route's rule places on the thread is decided under no
/// word, where that rule is asked by the call of a pair nobody can take.
/// Such a pair's rule, which takes no prefill, places a pair held to two
/// of three prefills each time it is asked: ahead of the call's first
/// decision, of that decision's picks, and of the list behind them. With
/// one such held pair ahead of the call and with two, and one behind it,
/// every held pair goes to the two prefills turn about.
#[test]
fn a_request_the_rule_places_is_decided_under_no_word() {
    for before in [1, 2] {
        let engine = turning();
        let lists = Lists::of(3, 3);
        let classes = lists.every();
        let first = Some(lists.prefill_id(0));
        let held = RefCell::new(Vec::new());
        let place_one = || {
            let prefill = placed_under(engine, &lists, first)[0];
            held.borrow_mut().push(prefill);
        };
        (0..before).for_each(|_| place_one());
        let no_prefill = |worker: &dyn Worker| {
            place_one();
            let id = worker_id(worker);
            (0..3).all(|place| lists.prefill_id(place) != id)
        };
        let nobody = PlaceRequest {
            admits: Some(&no_prefill),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        assert!(engine.place(&nobody).is_err(), "nobody takes it");
        place_one();
        let turns = held.take();
        assert_eq!(turns.len(), before + 12 + 1, "one at each ask of the rule");
        assert!(turn_about(&turns), "{before} ahead: {turns:?}");
    }
}

thread_local! {
    /// What [`RunsAtIssue`] runs at the next issue it hears on this thread,
    /// once.
    pub(in super::super) static AT_ISSUE: RefCell<Option<Box<dyn FnOnce()>>> =
        const { RefCell::new(None) };
}

/// A picker that names every worker the filters keep, in the list's order,
/// and hears the issue of a lease: at the next one it runs what a case
/// left on the thread for it ([`AT_ISSUE`]). So a case places a request
/// from inside another's issue, on that request's thread.
#[derive(Debug)]
struct RunsAtIssue;

impl Lifecycle for RunsAtIssue {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_decision_issued(&self, _: &Lease, _: &Decision) {
        if let Some(run) = AT_ISSUE.take() {
            run();
        }
    }
}

impl Picker for RunsAtIssue {
    fn name(&self) -> &'static str {
        "runs-at-issue"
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
}

/// A fresh engine under `document`, a stock one of round robin on each
/// side, with [`RunsAtIssue`] in the place of its decode profile's pick.
pub(in super::super) fn turning_beside_an_issue_hook(
    mut document: PolicySpec,
) -> &'static InProcess {
    let mut stages = StageRegistry::builtin();
    let added = stages.picker("runs-at-issue", || Box::new(RunsAtIssue));
    added.expect("a free name");
    document.generation = 1;
    let profile = document.profiles.get_mut("decode");
    profile.expect("the side's profile").pick = "runs-at-issue".into();
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    hosted(InProcess::new(spec.expect("the stages hold the picker")))
}

/// A request that a stage places on the thread at an issue is decided
/// under no word, where the issue is of the first decision of a pair
/// nobody can take. That decision gives the word back with the thread's
/// buffers, ahead of its issue. Under a rotation of the prefills, the
/// decode profile's picker hears the issue of a pair whose rule takes no
/// prefill, and places a pair held to two of three prefills there
/// ([`RunsAtIssue`]). With one such held pair ahead of the call and with
/// two, one at the issue and one behind the call, every held pair goes to
/// the two prefills turn about. Each round runs on a thread of its own.
/// Under a word that stood across the issue, the pair placed there took a
/// turn of such picks' own rotation, and the pair behind it broke the
/// order.
#[test]
fn a_request_a_stage_places_at_an_issue_is_decided_under_no_word() {
    for before in [1, 2] {
        let (turns, faults) = on_a_thread_of_its_own(move || {
            let document = PolicySpec::pair_presets("round_robin", "round_robin");
            let engine = turning_beside_an_issue_hook(document.expect("presets"));
            let lists: &'static Lists = Box::leak(Box::new(Lists::of(3, 3)));
            let first = Some(lists.prefill_id(0));
            let held = move || placed_under(engine, lists, first)[0];
            let mut turns: Vec<usize> = (0..before).map(|_| held()).collect();
            let at_issue: &'static Cell<Option<usize>> = Box::leak(Box::default());
            AT_ISSUE.set(Some(Box::new(move || at_issue.set(Some(held())))));
            let classes = lists.every();
            let no_prefill = |worker: &dyn Worker| {
                let id = worker_id(worker);
                (0..3).all(|place| lists.prefill_id(place) != id)
            };
            let nobody = PlaceRequest {
                admits: Some(&no_prefill),
                ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
            };
            assert!(engine.place(&nobody).is_err(), "nobody takes it");
            turns.extend(at_issue.get());
            turns.push(held());
            (turns, engine.faults())
        });
        assert_eq!(turns.len(), before + 2, "{before} ahead: one at the issue");
        assert!(turn_about(&turns), "{before} ahead: {turns:?}");
        assert_eq!(faults, 0, "{before} ahead: no stage panicked");
    }
}

/// [`turning`] under a canary that takes the pairs which carry a header.
/// The canary's prefill profile is the binding's own with [`InOrder`] in
/// the place of its pick, a picker that keeps no order, and its decode
/// profile is the binding's own. With it, the budget each decision of that
/// picker was given.
fn turning_under_a_canary_in_order() -> (&'static InProcess, Budgets) {
    let budgets = Budgets::default();
    let told = Arc::clone(&budgets);
    let mut stages = StageRegistry::builtin().following_first_decisions();
    let added = stages.picker("in-order", move || {
        Box::new(InOrder {
            heard: Heard::default(),
            budgets: Arc::clone(&told),
            panics: false,
        })
    });
    added.expect("a free name");
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    document.view.headers.insert(0, "x-canary".to_owned());
    let own = document.profiles.get("prefill");
    let mut next = own.expect("the side's profile").clone();
    next.pick = "in-order".into();
    document.profiles.insert("next-prefill".to_owned(), next);
    let sides = r#"{ "prefill": "next-prefill" }"#;
    let canary = format!(r#"{{ "profile": {sides}, "header": {{ "name": "x-canary" }} }}"#);
    document.bindings[0].canary = serde_json::from_str(&canary).ok();
    assert!(document.bindings[0].canary.is_some(), "{canary}");
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = InProcess::new(spec.expect("a valid document"));
    (hosted(engine), budgets)
}

/// Under a binding that names a canary, a side is said to take no turn of
/// a list where the canary's profile of it is the crate's own rotation
/// too. A pair the canary takes is decided by the canary's profiles, under
/// the word its call said ahead. Here the canary's prefill profile picks
/// by a picker that keeps no order, and a pair whose rule takes no decode
/// carries the canary's header. That picker is asked for its pick at the
/// call's first decision, as under no word. A word said of the binding's
/// own rotation there took the first prefill the stages kept, and asked
/// that picker nothing.
#[test]
fn a_side_a_canary_of_another_picker_decides_is_said_no_word() {
    let (engine, budgets) = turning_under_a_canary_in_order();
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    let no_decode = |worker: &dyn Worker| {
        let id = worker_id(worker);
        (0..3).all(|place| lists.decode_id(place) != id)
    };
    let carried: &dyn HeaderRead = &[("x-canary", "on")];
    let nobody = PlaceRequest {
        admits: Some(&no_decode),
        headers: carried,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    assert!(engine.place(&nobody).is_err(), "nobody takes it");
    assert_eq!(budgets.lock().len(), 1, "a pick at the first decision");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// The hold asks the rule among the places a pair's caller states for a
/// list and of no worker outside them, and a list the rule refuses no
/// worker of keeps its caller's places. Over four prefills of which the
/// caller states the last three, and three decodes. A rule that refuses
/// the third prefill sends six pairs to the second and the fourth turn
/// about, and is never asked of the first. A rule that refuses the first
/// decode alone leaves the prefills their caller's three places: six pairs
/// go to each of the three twice, and none to the first prefill.
#[test]
fn the_hold_keeps_to_the_places_a_pairs_caller_states() {
    let stated: &[u32] = &[1, 2, 3];
    // The prefills six pairs under `admits` are placed on.
    let six_under = |engine: &'static InProcess, lists: &Lists, admits: WorkerRule<'_>| {
        let classes = lists.every();
        let placed = |_| {
            let pair = PairLists {
                prefill_places: Some(stated),
                ..lists.under(&classes, &Open)
            };
            let request = PlaceRequest {
                admits: Some(admits),
                ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
            };
            let placement = engine.place(&request).expect("a placement");
            lists.places(&placement).0
        };
        (0..6).map(placed).collect::<Vec<usize>>()
    };
    let lists = Lists::of(4, 3);
    let (first, third) = (lists.prefill_id(0), lists.prefill_id(2));
    let of_first = Cell::new(0);
    let narrows = |worker: &dyn Worker| {
        let id = worker_id(worker);
        if id == first {
            of_first.set(of_first.get() + 1);
        }
        id != third
    };
    let six = six_under(turning(), &lists, &narrows);
    let (one, other) = (six[0], six[1]);
    assert!([one, other] == [1, 3] || [one, other] == [3, 1], "{six:?}");
    assert_eq!(six, [one, other, one, other, one, other]);
    assert_eq!(of_first.get(), 0, "no worker outside the stated places");

    let lists = Lists::of(4, 3);
    let refused = lists.decode_id(0);
    let narrows = |worker: &dyn Worker| worker_id(worker) != refused;
    let six = six_under(turning(), &lists, &narrows);
    let taken = |place: usize| six.iter().filter(|&&prefill| prefill == place).count();
    assert_eq!([0, 1, 2, 3].map(taken), [0, 2, 2, 2], "{six:?}");
}

/// A labelled pair that states its route's rule is held on each list to
/// the workers that carry its binding's labels and that the rule takes.
/// The workers the rule takes are the call's places ahead of its first
/// decision, and that decision holds each list to the labelled workers
/// among them. Over prefills and decodes of which two a list carry the
/// label, a rule that refuses one labelled worker of a list sends every
/// pair to that list's other one. A rule that takes a decode, and none
/// that carries the label, leaves the pair no decode: it is shed under
/// the labels' name, for the decodes.
#[test]
fn a_ruled_labelled_pair_is_held_to_the_meet_of_its_labels_and_its_rule() {
    let engine = named::gold("round_robin", "round_robin");
    // Prefills 0 and 1 carry the label, and decodes 1 and 2.
    let lists = named::carrying([&[true, true, false], &[false, true, true]]);
    let classes = lists.every();
    let placed = |refused: &[WorkerId]| -> Result<BTreeSet<(usize, usize)>, Unplaced> {
        let admits = |worker: &dyn Worker| !refused.contains(&worker_id(worker));
        let request = PlaceRequest {
            admits: Some(&admits),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let mut taken = BTreeSet::new();
        for _ in 0..8 {
            taken.insert(lists.places(&engine.place(&request)?));
        }
        Ok(taken)
    };
    let pairs = placed(&[lists.prefill_id(0)]);
    assert_eq!(pairs, Ok(BTreeSet::from([(1, 1), (1, 2)])), "a prefill");
    let pairs = placed(&[lists.decode_id(2)]);
    assert_eq!(pairs, Ok(BTreeSet::from([(0, 1), (1, 1)])), "a decode");
    let none = placed(&[lists.decode_id(1), lists.decode_id(2)]);
    let shed = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "binding-labels",
        retry_after_secs: 1,
        side: Some(PairSide::Decode),
    };
    assert_eq!(none, Err(shed));
}

/// A prompt the first binding of a document by size takes, and one it
/// leaves to the second ([`by_size`]).
pub(in super::super) const LONG: &[u32] = &[7; 8];
pub(in super::super) const SHORT: &[u32] = &[7; 7];

/// Puts a second binding ahead of `document`'s one binding, for a prompt
/// of eight token ids or more: the model's first binding then asks a fact
/// of the request, and no one binding answers for the model. That binding
/// names the profile `long` for its prefill side where the document holds
/// one, and the one binding's own prefill profile otherwise.
pub(in super::super) fn by_size(document: &mut PolicySpec) {
    let rest = document.bindings[0].clone();
    let mut long = rest.clone();
    long.matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    if document.profiles.contains_key("long") {
        let Some(ProfileNames::Sides(sides)) = &mut long.profile else {
            panic!("expected profiles by side");
        };
        sides.insert("prefill".to_owned(), "long".to_owned());
    }
    document.bindings = vec![long, rest];
}

/// [`turning`] under two bindings by a prompt's size ([`by_size`]), which
/// name the same two profiles.
fn turning_by_size() -> &'static InProcess {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    by_size(&mut document);
    hosted(engine_of(&document))
}

/// [`placed_by`] for a pair whose prompt is `tokens`.
fn placed_sized(
    engine: &'static InProcess,
    lists: &Lists,
    tokens: &[u32],
    admits: Option<WorkerRule<'_>>,
) -> [usize; 2] {
    let classes = lists.every();
    let request = PlaceRequest {
        admits,
        prompt: Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let placement = engine.place(&request).expect("a placement");
    let (prefill, decode) = lists.places(&placement);
    [prefill, decode]
}

/// A ruled pair is held ahead where its request's facts choose among its
/// model's pair bindings. The call asks ahead of those facts, so the hold
/// reads the pickers of every pair binding the model's requests can take.
/// Under round robin on both sides of two such bindings, a pair that
/// states a route's rule takes its turn on each list among the workers the
/// rule takes there, whichever binding its prompt's size names and
/// whichever worker of either list the rule refuses. Before, no pair of
/// such a model was held: its first decision took a turn of each whole
/// list, and one pick in three of them fell on the refused worker.
#[test]
fn a_ruled_pair_is_held_ahead_where_its_requests_facts_choose_its_binding() {
    for (size, tokens) in [("long", LONG), ("short", SHORT)] {
        for list in 0..2 {
            for refused in 0..3 {
                let engine = turning_by_size();
                let lists = Lists::of(3, 3);
                let rule = id_at(&lists, list, refused);
                let admits = |worker: &dyn Worker| worker_id(worker) != rule;
                let placed = || placed_sized(engine, &lists, tokens, Some(&admits));
                let case = format!("a {size} prompt, list {list}, {refused} refused");
                holds_the_turn_among_the_rules_workers(&case, list, refused, placed);
            }
        }
    }
}

/// A pair nobody can take takes no turn of a list where its request's
/// facts choose its binding either. A side is said to take none where
/// every binding the model's requests can take runs it under the crate's
/// own rotation. Run 600 times over three workers a list, two pairs with
/// no rule and then one whose rule takes no worker of a list: the pairs
/// with no rule go 400, 400 and 400 on each list.
#[test]
fn a_pair_nobody_can_take_takes_no_turn_where_its_facts_choose_its_binding() {
    for list in 0..2 {
        let engine = turning_by_size();
        let lists = Lists::of(3, 3);
        let none_of_it = |worker: &dyn Worker| {
            let id = worker_id(worker);
            (0..3).all(|place| id_at(&lists, list, place) != id)
        };
        let classes = lists.every();
        let mut shares = [[0_usize; 3]; 2];
        for _ in 0..600 {
            for _ in 0..2 {
                let [prefill, decode] = placed_sized(engine, &lists, LONG, None);
                shares[0][prefill] += 1;
                shares[1][decode] += 1;
            }
            let request = PlaceRequest {
                admits: Some(&none_of_it),
                prompt: Prompt {
                    tokens: Some(LONG),
                    ..Prompt::NONE
                },
                ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
            };
            assert!(engine.place(&request).is_err(), "list {list}");
        }
        assert_eq!(shares, [[400; 3]; 2], "list {list}");
    }
}

/// The hold stands for a model where any pair binding its requests can
/// take has a picker that takes turns: its call asks ahead of the facts
/// that choose the binding. Here a long prompt pairs under a prefill
/// profile of round robin, and every other request under two pickers that
/// keep no order. A rule that takes every worker of three prefills and
/// three decodes is asked of the six ahead of the decision and then of the
/// pick's two, whichever binding the request takes. A request under the
/// pickers that keep no order pays that pass, and is decided among its
/// rule's workers.
#[test]
fn a_pair_is_held_ahead_where_another_binding_of_its_model_takes_turns() {
    let mut document = PolicySpec::pair_presets("power_of_two", "power_of_two").expect("presets");
    document.generation = 1;
    let mut lent = PolicySpec::preset("round_robin").expect("a built-in preset");
    let long = lent.profiles.remove("round_robin");
    let long = long.expect("the preset's profile");
    document.profiles.insert("long".into(), long);
    by_size(&mut document);
    let engine = hosted(engine_of(&document));
    let lists = Lists::of(3, 3);
    for (size, tokens) in [("long", LONG), ("short", SHORT)] {
        let asked = Cell::new(0);
        let every = |_: &dyn Worker| {
            asked.set(asked.get() + 1);
            true
        };
        placed_sized(engine, &lists, tokens, Some(&every));
        assert_eq!(asked.get(), 8, "a {size} prompt: the six, then the pick");
    }
}

/// The hold reads a binding's canary too: a pair the canary takes is
/// decided by the canary's profiles. Under a binding whose own two pickers
/// keep no order and a canary whose prefill profile takes turns, a rule
/// that refuses the first of three prefills sends six pairs the canary
/// takes to the two others turn about. Before, no pair of that binding was
/// held: one first decision in three of the canary's took the first
/// prefill's turn, and the pair was decided again.
#[test]
fn a_pair_is_held_ahead_where_its_bindings_canary_takes_turns() {
    let stages = StageRegistry::builtin().following_first_decisions();
    let mut document = PolicySpec::pair_presets("power_of_two", "power_of_two").expect("presets");
    document.generation = 1;
    document.view.headers.insert(0, "x-canary".to_owned());
    let mut lent = PolicySpec::preset("round_robin").expect("a built-in preset");
    let next = lent.profiles.remove("round_robin");
    let next = next.expect("the preset's profile");
    document.profiles.insert("next-prefill".into(), next);
    let sides = r#"{ "prefill": "next-prefill" }"#;
    let canary = format!(r#"{{ "profile": {sides}, "header": {{ "name": "x-canary" }} }}"#);
    document.bindings[0].canary = serde_json::from_str(&canary).ok();
    assert!(document.bindings[0].canary.is_some(), "{canary}");
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = hosted(InProcess::new(spec.expect("a valid document")));
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    let first = lists.prefill_id(0);
    let admits = |worker: &dyn Worker| worker_id(worker) != first;
    let carried: &dyn HeaderRead = &[("x-canary", "on")];
    let placed = |_| {
        let request = PlaceRequest {
            admits: Some(&admits),
            headers: carried,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let placement = engine.place(&request).expect("a placement");
        lists.places(&placement).0
    };
    let six: Vec<usize> = (0..6).map(placed).collect();
    assert!(turn_about(&six), "{six:?}");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// A side is said to take no turn of a list where every binding its
/// model's requests can take runs it under the crate's own rotation: the
/// word is said ahead of the decision that finds the request's binding.
/// Here a long prompt pairs under a prefill picker that keeps no order,
/// and every other request under round robin on both sides. A pair of a
/// long prompt whose rule takes no decode has that picker asked for its
/// pick at the call's first decision, as under no word. A word said of the
/// other binding's rotation there took the first prefill the stages kept,
/// and asked that picker nothing.
#[test]
fn a_side_another_binding_of_its_model_picks_by_another_picker_is_said_no_word() {
    let budgets = Budgets::default();
    let told = Arc::clone(&budgets);
    let mut stages = StageRegistry::builtin().asking_by_placing_calls();
    let added = stages.picker("in-order", move || {
        Box::new(InOrder {
            heard: Heard::default(),
            budgets: Arc::clone(&told),
            panics: false,
        })
    });
    added.expect("a free name");
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    let own = document.profiles.get("prefill");
    let mut long = own.expect("the side's profile").clone();
    long.pick = "in-order".into();
    document.profiles.insert("long".to_owned(), long);
    by_size(&mut document);
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = hosted(InProcess::new(spec.expect("a valid document")));
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    let no_decode = |worker: &dyn Worker| {
        let id = worker_id(worker);
        (0..3).all(|place| lists.decode_id(place) != id)
    };
    let nobody = PlaceRequest {
        admits: Some(&no_decode),
        prompt: Prompt {
            tokens: Some(LONG),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    assert!(engine.place(&nobody).is_err(), "nobody takes it");
    assert_eq!(budgets.lock().len(), 1, "a pick at the first decision");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}
