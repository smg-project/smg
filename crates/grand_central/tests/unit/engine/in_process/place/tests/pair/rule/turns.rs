//! For these pairs a rotating picker on either side triggers `Ahead` before the
//! first decision. When a pair is held, round robin rotates each narrowed list
//! separately, as in the classic gateway. A list left whole shares its rotation
//! with requests that have no rule.
//!
//! The hold precedes binding selection. A rotating picker in any pair binding
//! or canary the model can use suffices, even if the request selects another.
//! An unbound profile can set the spec's mark but cannot trigger the hold.
//!
//! If the rule empties a list, the classic gateway asks no policy. Here the first
//! decision sees every place in these lists. To spare ordinary turns, it uses a
//! separate rotation on a side only if every possible binding and canary uses the
//! built-in rotation there. This thread-local word lasts for that decision alone,
//! even on panic. Applying it to a different picker could select the first remaining
//! worker without consulting that picker.

use super::*;
use crate::document::spec::{Bounds, ProfileNames};

pub(super) fn turning() -> &'static InProcess {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    hosted(engine_of(&document))
}

/// Replace `side` with `InOrder`, which keeps no rotation. Only that picker records leases.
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

fn placed_under(
    engine: &'static InProcess,
    lists: &Lists,
    refused: Option<WorkerId>,
) -> [usize; 2] {
    let admits = |worker: &dyn Worker| Some(worker_id(worker)) != refused;
    let rule: Option<WorkerRule<'_>> = refused.is_some().then_some(&admits);
    placed_by(engine, lists, rule)
}

/// List 0 is prefill and list 1 is decode.
pub(super) fn id_at(lists: &Lists, list: usize, place: usize) -> WorkerId {
    if list == 0 {
        lists.prefill_id(place)
    } else {
        lists.decode_id(place)
    }
}

/// Expected checks for a held pick on equal lists of `workers` places each.
/// Check each list once in order, prefills first, then both picks.
pub(super) fn calls_of(lists: &Lists, workers: usize, at: [usize; 2]) -> Vec<WorkerId> {
    let prefills = (0..workers).map(|place| (0, place));
    let decodes = (0..workers).map(|place| (1, place));
    let asked = prefills.chain(decodes).chain([(0, at[0]), (1, at[1])]);
    asked
        .map(|(list, place)| id_at(lists, list, place))
        .collect()
}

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

/// Trying four refused decodes before narrowing would spend a second prefill turn.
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

/// These accepted workers cannot pair. The held decision comes first under round
/// robin and second under `power_of_two`. The gateway also finds no decode.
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

/// The extra pass before the decision reaches decodes only if a prefill qualifies.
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

/// If all prefills qualify and no decode does, the later decision gets no decode
/// and takes no prefill turn.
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

/// Interrupt six alternating placements after `before` turns to detect a change of rotation.
/// Try both offsets (one and two). A stray rotation could start on either prefill.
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

pub(in super::super) fn turn_about(turns: &[usize]) -> bool {
    let (one, other) = (turns[0], turns[1]);
    let about = |turn: usize| if turn.is_multiple_of(2) { one } else { other };
    one != 0
        && other != 0
        && one != other
        && (0..turns.len()).all(|turn| turns[turn] == about(turn))
}

/// Scratch persists across calls on a thread. A leaked word could affect the entire
/// next case and hide the change of rotation. Propagate the case's panic unchanged.
pub(in super::super) fn on_a_thread_of_its_own<T: Send>(case: impl FnOnce() -> T + Send) -> T {
    match thread::scope(|scope| scope.spawn(case).join()) {
        Ok(answer) => answer,
        Err(panic) => resume_unwind(panic),
    }
}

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

/// The twelve nested placements cover the early pass, pick checks and later list checks.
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

/// The hook lets a stage place a nested request on the issuing thread.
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

/// The spec must have a `decode` profile for the issue hook.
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

/// The decision must return its word with the thread's buffers before issuing the lease.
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

/// The header selects `InOrder` for prefill and leaves decode unchanged.
/// The recorded budgets show whether the canary's picker ran.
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

/// A rule that accepts every stated prefill must preserve the caller's subset.
#[test]
fn the_hold_keeps_to_the_places_a_pairs_caller_states() {
    let stated: &[u32] = &[1, 2, 3];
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

/// The decision applies binding labels after the hold, so labels can still empty a side.
#[test]
fn a_ruled_labelled_pair_is_held_to_the_meet_of_its_labels_and_its_rule() {
    let engine = named::gold("round_robin", "round_robin");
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

/// These prompts straddle the inclusive eight-token cutoff in `by_size`.
pub(in super::super) const LONG: &[u32] = &[7; 8];
pub(in super::super) const SHORT: &[u32] = &[7; 7];

/// Split a single binding so the model alone cannot select one. The long branch
/// inherits the prefill profile unless the spec supplies `long`.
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

fn turning_by_size() -> &'static InProcess {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    by_size(&mut document);
    hosted(engine_of(&document))
}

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

/// Even short prompts pay for both list checks because long prompts use round robin.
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
