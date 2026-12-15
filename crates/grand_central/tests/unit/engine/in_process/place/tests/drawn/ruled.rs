//! Under `stock`, a plain ruled request without a budget can draw from 16 workers up.
//! A refused row ends a draw on shorter lists. On longer ones the draw can retry after
//! a rule or filter rejects a row. If it runs out, the full decision applies the same rule.
//! Both distribution tests count these fallbacks and subsequent whole-list decisions.
//! A rule panic reaches the caller with its payload, just as on the whole list. A stage
//! panic counts as an engine fault instead.

use std::{
    cell::Cell,
    panic::{catch_unwind, AssertUnwindSafe},
};

use super::*;
use crate::engine::{decision::ADMITS, framework::DRAW_BOUND, records, view::Constraints};

fn place_of(list: &[Arc<dyn Worker>], placement: &Placement<'_>) -> usize {
    let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
    list.iter().position(taken).expect("a worker of the list")
}

/// `share` is the expected count in `requests` trials. The count's variance is
/// `share * (requests - share) / requests`. These tests use no fixed seed. In the normal
/// limit, a fair count falls outside six standard deviations about twice per billion.
fn within_six_deviations(count: u32, share: u32, requests: u32) -> bool {
    let apart = u64::from(count.abs_diff(share));
    let (share, requests) = (u64::from(share), u64::from(requests));
    apart * apart * requests <= 36 * share * (requests - share)
}

/// On these lists, a successful draw calls the rule twice plus once per rejection.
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

/// Rejecting a worker must consume the same seed stream as `not-tried` at the same instant.
/// Compare first targets only when the decision drew first. Both draws must give up together.
#[test]
fn the_place_drawn_under_a_rule_is_the_draws_pick_with_the_refused_workers_excluded() {
    let engine = hosted(engine_of(&stock()));
    let loaded = engine.loaded();
    let spec = &loaded.document.spec;
    for (size, takes_one_in) in [(16, 1), (64, 1), (64, 2), (64, 4)] {
        let list = pool(size);
        // Vary the load to exercise both seeded ties and unequal pairs.
        for (at, worker) in list.iter().enumerate() {
            for _ in 0..at % 3 {
                worker.increment_load();
            }
        }
        // Every rule here accepts these two workers, so only the profile filters reject them.
        list[5].set_status(WorkerStatus::NotReady);
        list[9].set_overloaded(true);
        let members = PublishedList::new(Arc::clone(&list));
        let own = loaded.members_of(members.lent());
        let (profile, _) = own.alone(spec, MODEL).expect("the list's word");
        let request = stated(&members, Prompt::NONE);
        let call = Call::default();
        let made = Made::asked(loaded, &request, &call);
        let plain = made.plain().expect("a plain request");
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
        // With one worker in four admitted, about four seeds in ten exhaust the bound.
        match takes_one_in {
            1 => assert_eq!((drawn, passed), (256, 0), "{size} workers"),
            2 => assert!(drawn > 224 && passed > 0, "{drawn} drawn, {passed} passed"),
            _ => assert!(drawn > 128 && passed > 32, "{drawn} drawn, {passed} passed"),
        }
    }
}

/// Without sends, the expected share is 500 per worker, with six deviations allowing 132
/// either way. Two consecutive exhausted draws also send the next request to the full list.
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
    // At 31 degrees of freedom, 102 is the first integer with a smaller upper tail than
    // the two-sided six-deviation normal bound. Expect about four draws per request
    // and a full list about once per 50 requests.
    let calls = asked.get();
    assert!(calls < REQUESTS * 8, "the rule was asked {calls} times");
}

/// An admitted worker with `i` requests in flight wins `7 - i` of 28 pairs. Idle workers
/// outside the rule cannot win. About three draws in ten run out.
#[test]
fn a_draw_among_a_rules_workers_gives_each_its_share_by_its_load() {
    const REQUESTS: u32 = 224_000;
    const PAIRS: u32 = 28;
    let engine = hosted(engine_of(&stock()));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let list = pool(32);
    // At 8,000 requests per pair, even the smallest nonzero share puts a 10% error about
    // nine deviations out. The six-deviation test detects it in about 998 runs per 1,000.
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

/// A successful draw here needs at most ten rule calls. Eight rejections before finding
/// a pair send this request and the next to the full list.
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
    // With three of 32 excluded, about one draw in 18 million runs out. Allow one pair of
    // full lists here. Two exhaustions in 256 requests occur about once in ten billion runs.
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

/// A nonplain request such as a retry checks the whole list even at 64 workers.
/// With only one eligible worker, a draw cannot fill a pair.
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

/// Rule time counts against the request budget. A draw would ignore it and place the slow case.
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

/// When the rule takes few workers, exhaustion makes the list wary. Two initial refusals
/// skip the draw and reduce the wait exponent by one here.
#[test]
fn a_list_whose_ruled_draw_ran_out_asks_two_workers_first_and_waits() {
    let engine = hosted(engine_of(&stock()));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    // Each full pass checks every worker once. After turn 0 only these turns add two
    // checks first. Longer lists start waiting later and skip fewer draws.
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

/// The wait belongs to the list across rules. A successful draw clears it but can leave
/// the list wary, so two checks still precede the two draws.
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
    let asks_under = |rule: &dyn Fn(&dyn Worker) -> bool| {
        asked.set(0);
        let request = PlaceRequest {
            admits: Some(rule),
            ..stated(&members, Prompt::NONE)
        };
        let placed = engine.place(&request).is_ok();
        (asked.get(), placed)
    };
    let few: Vec<(u32, bool)> = (0..3).map(|_| asks_under(&none)).collect();
    assert_eq!(few, [(16 + DRAW_BOUND, false), (16, false), (18, false)]);
    let all: Vec<(u32, bool)> = (0..4).map(|_| asks_under(&every)).collect();
    assert!(all[0].0 >= 16 && all[0].1, "{all:?}");
    assert_eq!(all[1..], [(4, true), (4, true), (4, true)], "{all:?}");
    assert_eq!(asks_under(&none), (18, false), "two workers and the list");
}

/// The initial narrow rule makes the list wary for both rules. If two checks disagree,
/// a third breaks the tie. Only about one narrow request in 90 passes these checks.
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

/// With three of 16 workers admitted, exhaustion can trigger a wait without making the
/// list wary. Two or three extra calls before a full list would reveal a preliminary check.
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
    // A successful draw asks at most nine times here, fewer than the list's sixteen.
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

/// A rule taking few workers can set wariness to 15. Roughly one answered draw in
/// 256 reduces it by one, depending on the seed.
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

/// Refusing all 64 workers makes the list wary on the first exhaustion, without a wait.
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

/// The rule has returned by the time the stage panics, so the caller must see no rule panic.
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
