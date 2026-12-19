//! At rest, round robin uses the admitted set's rotation key from the list's rows
//! without a pass, even on the first pick and for narrow rules.
//! Either way the rotation must match a whole decision's.

use super::*;
use crate::engine::framework::HeldAhead;

/// Arguments are the worker's index and the list size.
type Takes = fn(usize, usize) -> bool;

/// Overload the last admitted worker for part of the run to exercise both transitions.
fn held_run(fresh: Fresh, size: usize, takes: Takes) -> Vec<usize> {
    let list = pool(size);
    let members = PublishedList::with_summary(
        Arc::clone(&list),
        smg_worker::runtime::PoolRoutingSummary::from_workers(&list),
    );
    let engine = fresh();
    let ids: Vec<WorkerId> = list
        .iter()
        .map(|worker| worker_id(worker.as_ref()))
        .collect();
    let admits = |worker: &dyn Worker| {
        let id = worker_id(worker);
        let at = ids.iter().position(|held| *held == id);
        at.is_some_and(|at| takes(at, size))
    };
    let moved = (0..size).rev().find(|&at| takes(at, size));
    let moved = &list[moved.expect("the rule takes a worker")];
    let stretch = size + 2..2 * size;
    (0..3 * size + 7)
        .map(|turn| {
            moved.set_overloaded(stretch.contains(&turn));
            placed_by(engine, &list, &members, Some(&admits))
        })
        .collect()
}

/// The preset and whole decisions must still agree while overload forces a pass.
#[test]
fn a_held_requests_turn_at_rest_is_the_whole_decisions_at_every_size() {
    let rules: [(&str, Takes); 4] = [
        ("all but the first", |at, _| at != 0),
        ("all but every third", |at, _| at % 3 != 1),
        ("the last two alone", |at, size| at + 2 >= size),
        ("all but the last", |at, size| at + 1 != size),
    ];
    for size in [3, 17, 64, 200] {
        for (rule, takes) in rules {
            let [(_, short), others @ ..] = turning();
            let placed = held_run(short, size, takes);
            assert!(
                placed.iter().all(|&at| takes(at, size)),
                "{size} workers, {rule}: the rule's workers alone"
            );
            for (road, fresh) in others {
                let whole = held_run(fresh, size, takes);
                assert_eq!(placed, whole, "{size} workers, {rule}: {road}");
            }
        }
    }
}

#[test]
fn a_held_request_over_a_list_at_rest_is_picked_by_no_pass() {
    const ROUNDS: usize = 3;
    for size in [3, 16, 64] {
        let engine = hosted(preset("round_robin"));
        let list = pool(size);
        let members = PublishedList::with_summary(
            Arc::clone(&list),
            smg_worker::runtime::PoolRoutingSummary::from_workers(&list),
        );
        let read = || passed_by(|| placed_under(engine, &list, &members, Some(0)));
        let mut turns = vec![0; size];
        for turn in 0..ROUNDS * (size - 1) {
            let (passed, at) = read();
            assert_eq!(passed, None, "{size} workers, turn {turn}: no pass");
            turns[at] += 1;
        }
        let mut even = vec![ROUNDS; size];
        even[0] = 0;
        assert_eq!(turns, even, "{size} workers: a turn each a round");
        assert!(list[size - 1].set_overloaded(true));
        let (passed, at) = read();
        let others: Vec<u32> = (1..size as u32 - 1).collect();
        assert_eq!(passed, Some(others), "{size} workers: the pass");
        assert_ne!(at, size - 1, "{size} workers: no overloaded worker");
        assert!(list[size - 1].set_overloaded(false));
        assert_eq!(read().0, None, "{size} workers: the list rests again");
    }
}

/// With O(1) summary availability, even a narrow rule skips the pass at rest and falls back
/// to scanning only its own workers when any worker in the list carries a veto.
#[test]
fn a_narrow_rule_takes_no_pass_at_rest_and_falls_back_on_veto() {
    for size in [16, 64] {
        let engine = hosted(preset("round_robin"));
        let list = pool(size);
        let members = PublishedList::with_summary(
            Arc::clone(&list),
            smg_worker::runtime::PoolRoutingSummary::from_workers(&list),
        );
        let last = worker_id(list[size - 1].as_ref());
        let alone = |worker: &dyn Worker| worker_id(worker) == last;
        let passed = || {
            let (passed, at) = passed_by(|| placed_by(engine, &list, &members, Some(&alone)));
            assert_eq!(at, size - 1, "{size} workers: the last alone");
            passed
        };
        let own = Some(vec![size as u32 - 1]);
        assert_eq!(
            [passed(), passed()],
            [None, None],
            "{size} workers: at rest"
        );
        assert!(list[0].set_overloaded(true));
        assert_eq!(
            [passed(), passed()],
            [own.clone(), own],
            "{size} workers: veto falls back to narrow pass"
        );
        assert!(list[0].set_overloaded(false));
        assert_eq!(
            passed(),
            None,
            "{size} workers: returns to rest immediately after recovery"
        );
    }
}

/// Keep the default [`Picker::pick_among`], which always takes the first worker.
#[derive(Debug, Default)]
struct HostTurns(RoundRobin);

impl Lifecycle for HostTurns {}

impl Picker for HostTurns {
    fn name(&self) -> &'static str {
        "host-turns"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn picks_alone(&self) -> bool {
        true
    }

    fn takes_turns(&self) -> bool {
        true
    }

    fn pick_alone(
        &self,
        pool: &PoolWord<'_>,
        keep: &mut dyn FnMut(usize) -> bool,
    ) -> Option<usize> {
        self.0.pick_alone(pool, keep)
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
        self.0.pick(facts, candidates, kept, scores, band, out);
    }
}

/// Only the built-in rotation picks directly among held workers. A host picker like
/// `HostTurns` must rotate them through its own `pick` in a whole decision.
#[test]
fn a_hosts_own_picker_that_takes_turns_still_turns_its_ruled_requests() {
    let mut stages = StageRegistry::builtin();
    let added = stages.picker("host-turns", || Box::new(HostTurns::default()));
    added.expect("a free name");
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.generation = 1;
    let profile = document.profiles.get_mut("round_robin");
    profile.expect("the preset's profile").pick = "host-turns".into();
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = hosted(InProcess::new(spec.expect("the stages hold the picker")));
    let handle = engine.spec();
    let alone = matches!(handle.place_for(MODEL, Phase::Single), Place::Alone(_));
    assert!(alone, "one pick decides a plain request's place");
    let turns = handle.engine().turns_for(MODEL, Phase::Single);
    assert_eq!(turns, HeldAhead::Yes(false), "the picker takes turns");
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let six: Vec<usize> = (0..6)
        .map(|_| placed_under(engine, &list, &members, Some(0)))
        .collect();
    assert_eq!(six[0], 3 - six[1], "the second and the third: {six:?}");
    assert_eq!(six[..2], six[2..4], "turn about: {six:?}");
    assert_eq!(six[..2], six[4..], "turn about: {six:?}");
}

/// A refusal at the pick overrides acceptance during the hold. The next decision
/// uses the held set and skips the refused pick while another worker remains.
#[test]
fn a_held_pick_its_rule_refuses_is_decided_again_among_the_workers_held() {
    let engine = hosted(preset("round_robin"));
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let id = |at: usize| worker_id(list[at].as_ref());
    let asked = RefCell::new(Vec::new());
    // Call 4 is the pick's: the rule refuses whichever worker it is.
    let admits = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        asked.borrow().len() != 4 && worker_id(worker) != id(0)
    };
    let placed = placed_by(engine, &list, &members, Some(&admits));
    assert_eq!(placed, 1, "the worker the pick did not name");
    let calls = [0, 1, 2, 2, 1].map(id);
    assert_eq!(*asked.borrow(), calls, "the list, the pick, the target");
}
