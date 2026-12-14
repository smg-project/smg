//! The pick of a request held ahead to the workers its rule takes: over a
//! list at rest its turn is the whole decision's at every size and no pass
//! reads a worker, a rule that takes few workers of a long list asks the
//! list nothing, a host's own picker turns its ruled requests itself, and
//! a held pick its rule refuses is decided again among the workers held.

use super::*;
use crate::engine::framework::HeldAhead;

/// Whether a rule of the cases below takes the worker at a place of a
/// list of some size.
type Takes = fn(usize, usize) -> bool;

/// The places a run of ruled requests is placed on, one a request: a fresh
/// engine of one of round robin's roads over a fresh list of `size`
/// workers, under the rule `takes`. The last worker the rule takes is
/// overloaded for a stretch of the run, so the list rests, moves and rests
/// again.
fn held_run(fresh: Fresh, size: usize, takes: Takes) -> Vec<usize> {
    let list = pool(size);
    let members = PublishedList::new(Arc::clone(&list));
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

/// A ruled request held to the workers its rule takes is placed on the
/// same worker on each of round robin's roads, request for request. Over a
/// list at rest the preset's pick is the turn of the set of the rule's
/// workers, named by the list's rows with no pass over the places, and a
/// whole decision held to the same places turns that set's rotation too.
/// While a worker of the rule's is overloaded the preset's pass picks, as
/// before, and the roads still read the same.
///
/// Fresh engines, one of each road, are asked the same run of requests
/// over lists of 3, 17, 64 and 200 workers, under four rules: one that
/// refuses the first worker, one that refuses every third, one that takes
/// the last two alone, and one that refuses the last.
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
            // The preset first: its plain request is a place, and so is
            // its held one.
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

/// Over a list at rest no pass runs for a held request's pick
/// ([`passed_by`]), from the list's first request on: the key of the
/// rule's workers is folded from the list's rows, and the pick is that
/// set's turn. The rule's workers still take turns: a whole number of
/// rounds gives each the same count.
///
/// A request over a list one worker of which is overloaded is picked by
/// the pass, which keeps each other place the rule takes once, in the
/// list's order, and the list rests again when that worker does. At 3, 16
/// and 64 workers, under a rule that refuses the first.
#[test]
fn a_held_request_over_a_list_at_rest_is_picked_by_no_pass() {
    const ROUNDS: usize = 3;
    for size in [3, 16, 64] {
        let engine = hosted(preset("round_robin"));
        let list = pool(size);
        let members = PublishedList::new(Arc::clone(&list));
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

/// A rule that takes few workers of a long list asks the list nothing.
/// Behind a published state that moved the question asks every worker of
/// the list, which costs more than the reads of the rule's own workers,
/// so its pass reads those workers, as before.
///
/// Over 16 and 64 workers, under a rule that takes the last worker alone:
/// a pass runs for each request and keeps that worker. So it does behind
/// a request whose rule refuses the first worker alone, which asks the
/// list and runs no pass: the narrow rule takes no answer of the list.
#[test]
fn a_rule_that_takes_few_workers_of_a_long_list_asks_the_list_nothing() {
    for size in [16, 64] {
        let engine = hosted(preset("round_robin"));
        let list = pool(size);
        let members = PublishedList::new(Arc::clone(&list));
        let last = worker_id(list[size - 1].as_ref());
        let alone = |worker: &dyn Worker| worker_id(worker) == last;
        // What a pass kept for one request: under the rule that refuses
        // the first worker, or under the one that takes the last.
        let passed = |wide: bool| {
            let (passed, at) = passed_by(|| {
                if wide {
                    placed_under(engine, &list, &members, Some(0))
                } else {
                    placed_by(engine, &list, &members, Some(&alone))
                }
            });
            assert!(wide || at == size - 1, "{size} workers: the last alone");
            passed
        };
        let own = Some(vec![size as u32 - 1]);
        let unasked = [passed(false), passed(false)];
        assert_eq!(
            unasked,
            [own.clone(), own.clone()],
            "{size} workers: its own"
        );
        let behind = [passed(true), passed(false), passed(false)];
        assert_eq!(
            behind,
            [None, own.clone(), own],
            "{size} workers: no answer taken"
        );
    }
}

/// A host's own picker that takes turns and places by itself: the
/// crate's rotation under another name, with the trait's default pick
/// among a set ([`Picker::pick_among`]), which takes the first.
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

/// The pick among a rule's workers is the crate's own rotation's alone.
/// A host's own picker that takes turns and keeps the default pick among
/// a set has its ruled requests decided whole, as before, and its own
/// `pick` turns them: over three workers with the first refused, six
/// such requests go to the second and the third turn about. By the
/// default every one of them would go to the second.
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

/// A rule that takes a worker when it is asked of the list and refuses
/// it as the pick of a request held ahead places no request on it: the
/// pick's answer stands. Under the preset, over three workers with the
/// first refused, the pick among the two others is the third. The rule
/// refuses it there, the call's next ask is decided whole among the
/// workers the hold kept, past the third, and the request goes to the
/// second. The rule pays five calls: the list's three, the pick, and the
/// second decision's target.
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
