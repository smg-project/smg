//! The cases of a plain request that states a route's rule, under a
//! document that draws each single place: over a list of sixteen workers
//! or more its place is drawn among the workers the rule takes
//! (`drawn_under_rule`), and the rule is asked of the workers the draws
//! land on and of no other. That the place is the draw's own pick with the
//! refused workers left out, at one seed; that each worker the rule takes
//! keeps its share; which requests are asked their rule of the list as
//! before; that a list whose draws run out is asked whole for its next
//! ruled requests; and that a list stands wary of a rule that takes few
//! workers, asks two workers ahead of a draw, and forgets the rule.

use std::{
    cell::Cell,
    panic::{catch_unwind, AssertUnwindSafe},
};

use super::*;
use crate::engine::{decision::ADMITS, framework::DRAW_BOUND, records, view::Constraints};

/// The place of the worker `placement` names in `list`.
fn place_of(list: &[Arc<dyn Worker>], placement: &Placement<'_>) -> usize {
    let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
    list.iter().position(taken).expect("a worker of the list")
}

/// Whether `count` of `requests` fair draws stands within six standard
/// deviations of `share`, the count its worker takes of them on average.
/// The deviation of such a count is the root of
/// `share * (requests - share) / requests`. No draw of these cases is
/// seeded, so a count crosses a closer bound by chance: in the normal
/// limit a fair draw stands outside six deviations twice in a thousand
/// million counts.
fn within_six_deviations(count: u32, share: u32, requests: u32) -> bool {
    let apart = u64::from(count.abs_diff(share));
    let (share, requests) = (u64::from(share), u64::from(requests));
    apart * apart * requests <= 36 * share * (requests - share)
}

/// Over sixteen workers and over 64, a plain request's rule is asked of
/// the workers its two draws land on, and of no other: of two workers
/// where it takes every worker, and of one more for each draw that lands
/// on the one worker it refuses. The place is a worker the rule takes,
/// under the profile's name, with the send owed and no lease issued.
#[test]
fn a_plain_request_with_a_rule_is_drawn_among_the_workers_its_rule_takes() {
    let engine = hosted(engine_of(&stock()));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let ids = || engine.leases.0.load(atomic::Ordering::Relaxed);
    let before = ids();
    for size in [16, 64] {
        let list = pool(size);
        let members = PublishedList::new(Arc::clone(&list));
        let first = worker_id(list[0].as_ref());
        for refuses_first in [false, true] {
            let asked = Cell::new(0_u32);
            let admits = |worker: &dyn Worker| {
                asked.set(asked.get() + 1);
                !(refuses_first && worker_id(worker) == first)
            };
            let mut placed = BTreeSet::new();
            for turn in 0..64 {
                let what =
                    format!("{size} workers, the first refused: {refuses_first}, turn {turn}");
                asked.set(0);
                let request = PlaceRequest {
                    admits: Some(&admits),
                    ..stated(&members, Prompt::NONE)
                };
                let placement = engine.place(&request).expect("a placement");
                let at = place_of(&list, &placement);
                assert!(!(refuses_first && at == 0), "{what}: the worker refused");
                assert!(placement.owes_events(), "{what}: the send is owed");
                assert_eq!(placement.profile, "power_of_two", "{what}");
                let calls = asked.get();
                if refuses_first {
                    let drawn = 2..=2 + DRAW_BOUND;
                    assert!(drawn.contains(&calls), "{what}: asked {calls} times");
                } else {
                    assert_eq!(calls, 2, "{what}: asked of the two rows drawn");
                }
                placed.insert(at);
            }
            assert!(placed.len() > size / 4, "{size} workers: {placed:?}");
        }
    }
    assert_eq!(ids(), before, "no lease takes an id");
}

/// The place drawn under a rule is the draw's own pick with the workers
/// the rule refuses left out. At one seed and instant it is the first
/// target of the decision the same bare facts are given with those
/// workers excluded, wherever that decision is its draw's: a row the rule
/// refuses is drawn past as a row the `not-tried` filter refuses is, so
/// both read the seed's stream alike. Where the rule's draws hold no two
/// rows before their bound, no place is named, and that decision is no
/// draw's either. Under a rule that refuses the first worker, that takes
/// every second and that takes every fourth, with requests in flight on
/// two workers in three, one worker not ready and one over its threshold.
#[test]
fn the_place_drawn_under_a_rule_is_the_draws_pick_with_the_refused_workers_excluded() {
    let engine = hosted(engine_of(&stock()));
    let loaded = engine.loaded();
    let spec = &loaded.document.spec;
    for (size, takes_one_in) in [(16, 1), (64, 1), (64, 2), (64, 4)] {
        let list = pool(size);
        // A few requests in flight, by a worker's place: of the two rows a
        // draw compares one is the lighter, or the seed orders their tie.
        for (at, worker) in list.iter().enumerate() {
            for _ in 0..at % 3 {
                worker.increment_load();
            }
        }
        // Two workers a test of the profile refuses, each one the rule
        // takes under every rule here: a draw passes them as it passes a
        // worker the rule refuses.
        list[5].set_status(WorkerStatus::NotReady);
        list[9].set_overloaded(true);
        let members = PublishedList::new(Arc::clone(&list));
        let own = loaded.members_of(members.lent());
        let (profile, _) = own.alone(spec, MODEL).expect("the list's word");
        let request = stated(&members, Prompt::NONE);
        let call = Call::default();
        let made = Made::asked(loaded, &request, &call);
        let plain = made.plain().expect("a plain request");
        // One in so many workers is taken, from the second on: the first
        // worker is refused under each rule.
        let takes = |at: usize| at > 0 && (at - 1).is_multiple_of(takes_one_in);
        let refused: Vec<WorkerId> = (0..size)
            .filter(|&at| !takes(at))
            .map(|at| worker_id(list[at].as_ref()))
            .collect();
        let rule = |worker: &dyn Worker| !refused.contains(&worker_id(worker));
        let cx = Constraints {
            excluded: &refused,
            ..Constraints::default()
        };
        let (mut drawn, mut passed) = (0, 0);
        for seed in 0..256u64 {
            let what = format!("{size} workers, one in {takes_one_in} taken, seed {seed}");
            let now = Instant::now();
            let mut facts = made.bare(plain, seed).facts;
            let target = loaded.place_drawn_ruled(own, profile, &mut facts, now, &rule);

            let mut facts = made.bare(plain, seed).facts;
            let pool = own.records(spec, &engine.clock);
            let live = records::Live::of_front(spec.engine(), &engine.clock, now, None, None);
            let workers = own.workers();
            let whole = records::decide(spec.engine(), pool, workers, &live, &mut facts, &cx);
            let first = whole.pick().and_then(|pick| pick.targets.first().copied());
            if whole.trace().drew_first() {
                assert_eq!(target, first, "{what}: the draw's pick");
                let at = target.expect("a place").position as usize;
                assert!(takes(at), "{what}: worker {at}");
                drawn += 1;
            } else {
                assert_eq!(target, None, "{what}: no draw names a place");
                passed += 1;
            }
        }
        // A rule that refuses one worker runs no draw's bound out here.
        // One that takes a worker in four does at about four seeds in ten.
        match takes_one_in {
            1 => assert_eq!((drawn, passed), (256, 0), "{size} workers"),
            2 => assert!(drawn > 224 && passed > 0, "{drawn} drawn, {passed} passed"),
            _ => assert!(drawn > 128 && passed > 32, "{drawn} drawn, {passed} passed"),
        }
    }
}

/// The draw among a rule's workers keeps the picker's rule: every worker
/// the rule takes keeps its share, and none it refuses is placed. Over
/// 16,000 requests under a rule that takes every second worker of 64,
/// with no request sent, each of its 32 workers is placed within six
/// standard deviations of the even share of 500, which is 132 requests
/// there. The chi-square of the 32 counts against that share stays under
/// 102, at 31 degrees of freedom: the first whole number a fair draw
/// crosses more rarely than one count stands six deviations off in the
/// normal limit. The requests no draw answers are decided among the same
/// workers by the whole decision, and are counted with the rest: about
/// one in fifty, whose draws ran their bound out, and the next request
/// behind two such draws in a row.
#[test]
fn a_draw_among_a_rules_workers_places_each_of_them_evenly() {
    const REQUESTS: u32 = 16_000;
    const TAKEN: u32 = 32;
    let engine = hosted(engine_of(&stock()));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let list = pool(64);
    let members = PublishedList::new(Arc::clone(&list));
    let taken: Vec<WorkerId> = list
        .iter()
        .step_by(2)
        .map(|worker| worker_id(worker.as_ref()))
        .collect();
    let asked = Cell::new(0_u32);
    let admits = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        taken.contains(&worker_id(worker))
    };
    let mut placed = [0_u32; 64];
    for _ in 0..REQUESTS {
        let request = PlaceRequest {
            admits: Some(&admits),
            ..stated(&members, Prompt::NONE)
        };
        let placement = engine.place(&request).expect("a placement");
        placed[place_of(&list, &placement)] += 1;
    }
    let even = REQUESTS / TAKEN;
    let mut chi_square = 0.0;
    for (at, &count) in placed.iter().enumerate() {
        if at % 2 == 1 {
            assert_eq!(count, 0, "worker {at}, which the rule refuses");
        } else {
            assert!(
                within_six_deviations(count, even, REQUESTS),
                "worker {at}: {count} of {REQUESTS}"
            );
            let apart = f64::from(count) - f64::from(even);
            chi_square += apart * apart / f64::from(even);
        }
    }
    assert!(chi_square < 102.0, "a chi-square of {chi_square:.1}");
    // Four draws a request where one row in two is refused, and the list
    // of 64 for one request in fifty: far under a call a worker.
    let calls = asked.get();
    assert!(calls < REQUESTS * 8, "the rule was asked {calls} times");
}

/// The draw among a rule's workers keeps the picker's rule under load:
/// of the two workers drawn the better takes the request, here the one
/// with fewer requests in flight. Under a rule that takes eight workers
/// of 32, with none to seven requests in flight on them, the worker with
/// `i` in flight is the lighter of `7 - i` of the 28 pairs. So it takes
/// that share of the requests: over 224,000 of them each of the eight is
/// placed within six standard deviations of its share, the heaviest
/// never, and no worker the rule refuses, idle as each is. That bound is
/// 1,229 requests about the largest share of 56,000 and 526 about the
/// smallest of 8,000. The count of requests follows from the smallest
/// share: at 8,000 requests a pair a tenth of it is nine deviations of
/// its count. So six deviations hold every share inside a tenth, and a
/// share a tenth wrong crosses them at 998 plays in a thousand. The
/// requests no draw answers are decided among the same workers by the
/// whole decision, by the same rule, and are counted with the rest: the
/// ones whose draws ran their bound out, about three draws in ten, and
/// the ones the list is asked whole for behind them.
#[test]
fn a_draw_among_a_rules_workers_gives_each_its_share_by_its_load() {
    const REQUESTS: u32 = 224_000;
    const PAIRS: u32 = 28;
    let engine = hosted(engine_of(&stock()));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let list = pool(32);
    // The rule's eight workers stand four places apart, from the second.
    let taken: Vec<usize> = (0..8).map(|i| 1 + 4 * i).collect();
    for (in_flight, &at) in taken.iter().enumerate() {
        for _ in 0..in_flight {
            list[at].increment_load();
        }
    }
    let members = PublishedList::new(Arc::clone(&list));
    let ids: Vec<WorkerId> = taken
        .iter()
        .map(|&at| worker_id(list[at].as_ref()))
        .collect();
    let admits = |worker: &dyn Worker| ids.contains(&worker_id(worker));
    let mut placed = [0_u32; 32];
    for _ in 0..REQUESTS {
        let request = PlaceRequest {
            admits: Some(&admits),
            ..stated(&members, Prompt::NONE)
        };
        let placement = engine.place(&request).expect("a placement");
        placed[place_of(&list, &placement)] += 1;
    }
    let mut lighter_of = 7_u32;
    for &at in &taken {
        let share = REQUESTS / PAIRS * lighter_of;
        let count = placed[at];
        assert!(
            within_six_deviations(count, share, REQUESTS),
            "worker {at}: {count} of {REQUESTS}, its share {share}"
        );
        lighter_of = lighter_of.saturating_sub(1);
    }
    let among: u32 = taken.iter().map(|&at| placed[at]).sum();
    assert_eq!(among, REQUESTS, "no worker the rule refuses is placed");
}

/// A list of which a worker does not stand is drawn among the rule's
/// workers all the same: from sixteen workers on a draw is made again
/// behind a row a test refuses, as behind one the rule refuses. No worker
/// that is not ready is placed, none over its threshold beside the ones
/// that stand, and not the worker the rule refuses. A draw that answers
/// asks the rule of ten workers at the most. One that meets eight refused
/// rows first has its request asked of the list, and the next request
/// with it: with three rows of 32 refused that is one draw in eighteen
/// million, so the 256 requests hold one such draw at the most. A second
/// comes at one play in ten thousand million.
#[test]
fn a_draw_among_a_rules_workers_passes_a_worker_that_does_not_stand() {
    let engine = hosted(engine_of(&stock()));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let list = pool(32);
    list[3].set_status(WorkerStatus::NotReady);
    list[5].set_overloaded(true);
    let members = PublishedList::new(Arc::clone(&list));
    let first = worker_id(list[0].as_ref());
    let asked = Cell::new(0_u32);
    let admits = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        worker_id(worker) != first
    };
    // The requests whose rule was asked of the list: one whose draw ran
    // its bound out, and the request behind it. Each asks the rule of
    // every worker of the list.
    let size = u32::try_from(list.len()).expect("a list of 32 workers");
    let mut listed = 0_u32;
    for turn in 0..256 {
        asked.set(0);
        let request = PlaceRequest {
            admits: Some(&admits),
            ..stated(&members, Prompt::NONE)
        };
        let placement = engine.place(&request).expect("a placement");
        let at = place_of(&list, &placement);
        assert!(![0, 3, 5].contains(&at), "turn {turn}: worker {at}");
        let calls = asked.get();
        assert!(
            calls <= 2 + DRAW_BOUND || calls >= size,
            "turn {turn}: asked {calls} times"
        );
        listed += u32::from(calls >= size);
    }
    assert!(listed <= 2, "{listed} requests were asked of the list");
}

/// Under sixteen workers a ruled request is asked its rule of the list
/// ahead of its decision: a refused row ends a draw there, so no draw is
/// made among a rule's workers. Over a longer list a request that is not
/// plain is asked so too, here a retry. And one whose rule takes a single
/// worker of 64 is placed on it: its draws run their bound out, the rule
/// is asked of the list, and the decision among the rule's workers
/// answers.
#[test]
fn a_ruled_request_no_draw_answers_is_asked_its_rule_of_the_list() {
    let engine = hosted(engine_of(&stock()));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    for (size, retry) in [(8, false), (15, false), (64, true)] {
        let list = pool(size);
        let members = PublishedList::new(Arc::clone(&list));
        let asked = Cell::new(0_usize);
        let admits = |_: &dyn Worker| {
            asked.set(asked.get() + 1);
            true
        };
        let tried = [worker_id(list[0].as_ref())];
        let request = PlaceRequest {
            admits: Some(&admits),
            attempt: u8::from(retry),
            tried: &tried[..usize::from(retry)],
            ..stated(&members, Prompt::NONE)
        };
        engine.place(&request).expect("a placement");
        let calls = asked.get();
        assert!(calls >= size, "{size} workers: asked {calls} times");
    }
    let list = pool(64);
    let members = PublishedList::new(Arc::clone(&list));
    let only = worker_id(list[40].as_ref());
    let asked = Cell::new(0_usize);
    let admits = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        worker_id(worker) == only
    };
    for turn in 0..16 {
        asked.set(0);
        let request = PlaceRequest {
            admits: Some(&admits),
            ..stated(&members, Prompt::NONE)
        };
        let placement = engine.place(&request).expect("a placement");
        assert_eq!(placement.id(), only, "turn {turn}: the rule's one worker");
        let calls = asked.get();
        assert!(calls >= 64, "turn {turn}: asked {calls} times");
    }
}

/// A request that states a budget is not drawn: its rule is asked of the
/// list, and the time the rule takes is counted in the budget, as under
/// any document. Over 64 workers a rule that takes every worker is asked
/// of each of them for such a request, where the same request with no
/// budget asks it of the two rows drawn. And a rule that outlasts the
/// budget at each call sheds its request under `budget` over 16 workers:
/// a draw keeps no count of the budget, and would place the request.
#[test]
fn a_ruled_request_that_states_a_budget_is_asked_its_rule_of_the_list() {
    let engine = hosted(engine_of(&stock()));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let list = pool(64);
    let members = PublishedList::new(Arc::clone(&list));
    let asked = Cell::new(0_usize);
    let admits = |_: &dyn Worker| {
        asked.set(asked.get() + 1);
        true
    };
    for budget_micros in [0, 60_000_000] {
        asked.set(0);
        let request = PlaceRequest {
            admits: Some(&admits),
            budget_micros,
            ..stated(&members, Prompt::NONE)
        };
        engine.place(&request).expect("a placement");
        let calls = asked.get();
        if budget_micros == 0 {
            assert_eq!(calls, 2, "no budget: asked of the two rows drawn");
        } else {
            assert!(calls >= 64, "a budget: asked {calls} times");
        }
    }
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let slow = |_: &dyn Worker| {
        thread::sleep(Duration::from_millis(2));
        true
    };
    let request = PlaceRequest {
        admits: Some(&slow),
        budget_micros: 1_000,
        ..stated(&members, Prompt::NONE)
    };
    let shed = Unplaced::Shed {
        reason: ShedReason::Deadline,
        emptied_by: "budget",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(engine.place(&request).err(), Some(shed));
}

/// A list whose ruled draw ran out under a rule that takes few workers
/// is wary: its next ruled requests ask their rule of two workers ahead
/// of a draw, and try none where both refuse. Under a rule that takes no
/// worker of 16 the first request's draw runs out, and asks eight workers
/// beside the list. The next request is asked whole. Each request behind
/// it that is not asked whole asks two workers beside the list, and no
/// draw is made again. Such a request counts as a draw that named no
/// place, one lower: behind the second in a row the next request is
/// asked whole, then three, then seven, and seven behind each one from
/// then on. A longer list waits later and less: one of 64 workers from
/// the third such request in a row, for one request and then three, and
/// one of 256 from the fourth, for one. Every request is shed under the
/// rule's name, as before.
#[test]
fn a_list_whose_ruled_draw_ran_out_asks_two_workers_first_and_waits() {
    let engine = hosted(engine_of(&stock()));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    // The turns that ask two workers first, behind the draw of turn 0.
    let turns: [(usize, &[usize]); 3] = [
        (16, &[2, 4, 8, 16, 24, 32, 40]),
        (64, &[1, 2, 4, 8, 12, 16, 20]),
        (256, &[1, 2, 3, 5, 7, 9, 11]),
    ];
    for (size, two_first) in turns {
        let list = pool(size);
        let members = PublishedList::new(Arc::clone(&list));
        let asked = Cell::new(0_usize);
        let admits = |_: &dyn Worker| {
            asked.set(asked.get() + 1);
            false
        };
        let last = two_first.last().expect("a turn");
        // What each turn asks beside the list, which asks each worker once.
        let mut beside = Vec::new();
        for turn in 0..=*last {
            asked.set(0);
            let request = PlaceRequest {
                admits: Some(&admits),
                ..stated(&members, Prompt::NONE)
            };
            let shed = engine
                .place(&request)
                .expect_err("the rule takes no worker");
            let by_rule = matches!(
                shed,
                Unplaced::Shed {
                    emptied_by: ADMITS,
                    ..
                }
            );
            assert!(by_rule, "{size} workers, turn {turn}: {shed:?}");
            let calls = asked.get();
            assert!(calls >= size, "{size} workers, turn {turn}: {calls} calls");
            beside.push(calls - size);
        }
        let bound = DRAW_BOUND as usize;
        assert_eq!(beside[0], bound, "{size} workers: {beside:?}");
        let asked_first: Vec<usize> = (1..beside.len())
            .filter(|&turn| beside[turn] != 0)
            .collect();
        assert_eq!(asked_first, two_first, "{size} workers: {beside:?}");
        let two = asked_first.iter().all(|&turn| beside[turn] == 2);
        assert!(two, "{size} workers: {beside:?}");
    }
}

/// A draw that answers ends a list's wait, whatever rule a request
/// states, and the list stays wary. Under a rule that takes no worker of
/// 16 the first request's draw runs out, the second is asked whole, and
/// the third asks two workers first. The list is then asked whole for one
/// ruled request, here under a rule that takes every worker. The next
/// such request asks its two workers, draws and is answered. So every
/// request behind it is drawn: of four workers under that rule, two asked
/// first and two drawn. Under the first rule again a request asks two
/// workers and the list at once, and no draw is made for it.
#[test]
fn a_ruled_draw_that_answers_ends_the_lists_wait() {
    let engine = hosted(engine_of(&stock()));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let asked = Cell::new(0_u32);
    let none = |_: &dyn Worker| {
        asked.set(asked.get() + 1);
        false
    };
    let every = |_: &dyn Worker| {
        asked.set(asked.get() + 1);
        true
    };
    // The calls of one request's rule, and whether the request was placed.
    let asks_under = |rule: &dyn Fn(&dyn Worker) -> bool| {
        asked.set(0);
        let request = PlaceRequest {
            admits: Some(rule),
            ..stated(&members, Prompt::NONE)
        };
        let placed = engine.place(&request).is_ok();
        (asked.get(), placed)
    };
    // A draw that runs out, a request asked whole, and one that asks two
    // workers first: each beside the list's sixteen.
    let few: Vec<(u32, bool)> = (0..3).map(|_| asks_under(&none)).collect();
    assert_eq!(few, [(16 + DRAW_BOUND, false), (16, false), (18, false)]);
    // One request asked whole, then a draw that answers, then draws.
    let all: Vec<(u32, bool)> = (0..4).map(|_| asks_under(&every)).collect();
    assert!(all[0].0 >= 16 && all[0].1, "{all:?}");
    assert_eq!(all[1..], [(4, true), (4, true), (4, true)], "{all:?}");
    assert_eq!(asks_under(&none), (18, false), "two workers and the list");
}

/// On a list of two rules the one that takes few workers pays no draw at
/// each of its requests. Over 16 workers one rule refuses the first
/// worker and the other takes one worker. That rule's first request
/// draws and runs out, and its second is asked whole. From then on three
/// requests in four state the first rule. Each request of the second
/// asks two or three workers beside the list and tries no draw, but for
/// the one in ninety whose workers pass it. The first rule's requests
/// ask two or three workers ahead of their draw, and nearly all are
/// drawn, with no ask of the list. Every request is placed among its own
/// rule's workers.
#[test]
fn a_rule_that_takes_few_workers_asks_two_first_on_a_list_of_two_rules() {
    const ROUNDS: usize = 100;
    let engine = hosted(engine_of(&stock()));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let first = worker_id(list[0].as_ref());
    let only = worker_id(list[10].as_ref());
    let asked = Cell::new(0_usize);
    let wide = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        worker_id(worker) != first
    };
    let narrow = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        worker_id(worker) == only
    };
    // The calls of one request's rule, and the worker the request took.
    let asks_under = |rule: &dyn Fn(&dyn Worker) -> bool| {
        asked.set(0);
        let request = PlaceRequest {
            admits: Some(rule),
            ..stated(&members, Prompt::NONE)
        };
        let placement = engine.place(&request).expect("a placement");
        (asked.get(), placement.id())
    };
    let bound = DRAW_BOUND as usize;
    let (ran_out, _) = asks_under(&narrow);
    let (whole, _) = asks_under(&narrow);
    assert!(whole >= 16, "the list asks {whole} times");
    let drawn = whole + bound..=whole + bound + 1;
    assert!(
        drawn.contains(&ran_out),
        "{ran_out} calls, the list {whole}"
    );
    let (mut drawn_wide, mut passed) = (0, 0);
    for round in 0..ROUNDS {
        for _ in 0..3 {
            let (calls, id) = asks_under(&wide);
            assert_ne!(id, first, "round {round}: the worker refused");
            drawn_wide += usize::from(calls < 16);
        }
        let (calls, id) = asks_under(&narrow);
        assert_eq!(id, only, "round {round}: the rule's one worker");
        if calls > whole + 3 {
            // Its workers passed it: the draw behind them ran out.
            assert!(calls >= whole + 2 + bound, "round {round}: {calls}");
            passed += 1;
        } else {
            assert!(calls >= whole + 2, "round {round}: {calls} calls");
        }
    }
    assert!(passed <= ROUNDS / 10, "{passed} draws of the narrow rule");
    assert!(drawn_wide >= ROUNDS * 3 * 9 / 10, "{drawn_wide} drawn");
}

/// A rule that takes more than few workers leaves its list unwary: its
/// draws run out by chance, and none of its requests asks workers ahead
/// of a draw. Under a rule that takes three workers of 16, each request
/// is drawn with no ask of the list, or is asked whole behind a draw that
/// ran out, or runs its own draw out: the list is then asked beside
/// eight workers or more, and never beside two or three.
#[test]
fn a_rule_that_takes_more_than_few_workers_leaves_its_list_unwary() {
    let engine = hosted(engine_of(&stock()));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let taken: Vec<WorkerId> = [2, 7, 12]
        .iter()
        .map(|&at| worker_id(list[at].as_ref()))
        .collect();
    let asked = Cell::new(0_usize);
    let admits = |worker: &dyn Worker| {
        asked.set(asked.get() + 1);
        taken.contains(&worker_id(worker))
    };
    let mut calls = Vec::new();
    for turn in 0..400 {
        asked.set(0);
        let request = PlaceRequest {
            admits: Some(&admits),
            ..stated(&members, Prompt::NONE)
        };
        let placement = engine.place(&request).expect("a placement");
        assert!(taken.contains(&placement.id()), "turn {turn}");
        calls.push(asked.get());
    }
    // A draw that answers asks nine workers at the most, and the list
    // asks sixteen.
    let listed = calls.iter().copied().filter(|&asks| asks >= 16);
    let whole = listed.clone().min().expect("a request asked of the list");
    let bound = DRAW_BOUND as usize;
    let (mut waited, mut ran_out) = (0, 0);
    for asks in listed {
        if asks <= whole + 1 {
            waited += 1;
        } else {
            assert!(asks >= whole + bound, "{asks} calls, the list {whole}");
            ran_out += 1;
        }
    }
    assert!(waited > 0 && ran_out > 0, "{waited} whole, {ran_out} out");
}

/// A wary list forgets a rule that comes no more: one answered draw in
/// 256 counts its wariness one down, from fifteen. Behind a request whose
/// rule takes no worker, the next 200 draws of a rule that takes every
/// worker each ask two workers first: four calls. Behind 20,000 more the
/// list is wary no longer. A request of that rule asks the two workers it
/// draws, and one whose rule takes no worker draws again: it asks eight
/// workers beside the list.
#[test]
fn a_wary_list_forgets_a_rule_that_comes_no_more() {
    let engine = hosted(engine_of(&stock()));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let asked = Cell::new(0_u32);
    let none = |_: &dyn Worker| {
        asked.set(asked.get() + 1);
        false
    };
    let every = |_: &dyn Worker| {
        asked.set(asked.get() + 1);
        true
    };
    let asks_under = |rule: &dyn Fn(&dyn Worker) -> bool| {
        asked.set(0);
        let request = PlaceRequest {
            admits: Some(rule),
            ..stated(&members, Prompt::NONE)
        };
        let placed = engine.place(&request).is_ok();
        (asked.get(), placed)
    };
    assert_eq!(asks_under(&none), (16 + DRAW_BOUND, false));
    let (whole, placed) = asks_under(&every);
    assert!(whole >= 16 && placed, "asked whole: {whole} calls");
    for turn in 0..200 {
        assert_eq!(asks_under(&every), (4, true), "turn {turn}");
    }
    for _ in 0..20_000 {
        asks_under(&every);
    }
    assert_eq!(asks_under(&every), (2, true), "wary no longer");
    assert_eq!(asks_under(&none), (16 + DRAW_BOUND, false), "a draw again");
}

/// A rule that panics in the draw passes its panic to the caller with its
/// payload, as one that panics where it is asked of the list does, and no
/// fault of the engine is counted. The engine places the next request.
#[test]
fn a_rule_that_panics_in_the_draw_passes_its_panic_to_the_caller() {
    let engine = hosted(engine_of(&stock()));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let members = PublishedList::new(pool(64));
    let admits = |_: &dyn Worker| -> bool { panic!("this rule panics") };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..stated(&members, Prompt::NONE)
    };
    let raised = catch_unwind(AssertUnwindSafe(|| engine.place(&request).is_ok()));
    let payload = raised.expect_err("the rule's panic reaches the caller");
    assert_eq!(
        payload.downcast_ref::<&str>(),
        Some(&"this rule panics"),
        "the payload is the rule's own"
    );
    assert_eq!(engine.faults(), 0, "no fault of the engine");
    let plain = stated(&members, Prompt::NONE);
    assert!(engine.place(&plain).is_ok(), "the next request is placed");
}

/// A rule that panics where a wary list asks it of two workers ahead of a
/// draw passes its panic to the caller too, with its payload, and no
/// fault of the engine is counted. A request whose rule takes no worker
/// of 64 made the list wary, and such a list waits behind no first draw.
#[test]
fn a_rule_that_panics_ahead_of_a_draw_passes_its_panic_to_the_caller() {
    let engine = hosted(engine_of(&stock()));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let members = PublishedList::new(pool(64));
    let none = |_: &dyn Worker| false;
    let wary = PlaceRequest {
        admits: Some(&none),
        ..stated(&members, Prompt::NONE)
    };
    assert!(engine.place(&wary).is_err(), "the rule takes no worker");
    let asked = Cell::new(0_u32);
    let admits = |_: &dyn Worker| -> bool {
        asked.set(asked.get() + 1);
        panic!("this rule panics")
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..stated(&members, Prompt::NONE)
    };
    let raised = catch_unwind(AssertUnwindSafe(|| engine.place(&request).is_ok()));
    let payload = raised.expect_err("the rule's panic reaches the caller");
    assert_eq!(
        payload.downcast_ref::<&str>(),
        Some(&"this rule panics"),
        "the payload is the rule's own"
    );
    assert_eq!(asked.get(), 1, "asked of the first of the two workers");
    assert_eq!(engine.faults(), 0, "no fault of the engine");
}

/// A stage that panics in the draw among a rule's workers costs its
/// request alone, as in any draw: the fault is the engine's and is
/// counted once. The rule had answered of the two workers drawn, so the
/// panic is not taken for its own and does not reach the caller.
#[test]
fn a_stage_that_panics_in_a_ruled_draw_costs_its_request_alone() {
    let engine = hosted(beside(true));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let members = PublishedList::new(pool(64));
    let asked = Cell::new(0_u32);
    let admits = |_: &dyn Worker| {
        asked.set(asked.get() + 1);
        true
    };
    let request = PlaceRequest {
        admits: Some(&admits),
        ..stated(&members, Prompt::NONE)
    };
    let refused = engine.place(&request).expect_err("the stage panicked");
    assert!(
        matches!(refused, Unplaced::Refused(DecisionRefused::Faulted)),
        "{refused:?}"
    );
    assert_eq!(engine.faults(), 1);
    assert_eq!(asked.get(), 2, "the rule answered of the two workers drawn");
}
