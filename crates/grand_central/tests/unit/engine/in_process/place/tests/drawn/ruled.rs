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

/// The count's variance is `share * (requests - share) / requests`. In the normal limit, a fair
/// count falls outside six standard deviations about twice per billion.
fn within_six_deviations(count: u32, share: u32, requests: u32) -> bool {
    let apart = u64::from(count.abs_diff(share));
    let (share, requests) = (u64::from(share), u64::from(requests));
    apart * apart * requests <= 36 * share * (requests - share)
}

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

#[test]
fn the_place_drawn_under_a_rule_is_the_draws_pick_with_the_refused_workers_excluded() {
    let engine = hosted(engine_of(&stock()));
    let loaded = engine.loaded();
    let spec = &loaded.document.spec;
    for (size, takes_one_in) in [(16, 1), (64, 1), (64, 2), (64, 4)] {
        let list = pool(size);
        for (at, worker) in list.iter().enumerate() {
            for _ in 0..at % 3 {
                worker.increment_load();
            }
        }
        // Every rule here takes workers 5 and 9, so only the profile's filters refuse them.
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
            let target = loaded.place_drawn_ruled(own, profile, &mut facts, now, false, &rule);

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
    // At 31 degrees of freedom, 102 is the first integer with a smaller upper tail than
    // the two-sided six-deviation normal bound.
    assert!(chi_square < 102.0, "a chi-square of {chi_square:.1}");
    // Expect about four draws per request and a full list about once per 50 requests.
    let calls = asked.get();
    assert!(calls < REQUESTS * 8, "the rule was asked {calls} times");
}

#[test]
fn a_draw_among_a_rules_workers_gives_each_its_share_by_its_load() {
    const REQUESTS: u32 = 224_000;
    const PAIRS: u32 = 28;
    let engine = hosted(engine_of(&stock()));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
    let list = pool(32);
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

#[test]
fn a_list_whose_ruled_draw_ran_out_asks_two_workers_first_and_waits() {
    let engine = hosted(engine_of(&stock()));
    assert_eq!(first_under(engine), SingleFirst::Drawn);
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
            assert!(calls >= whole + 2 + bound, "round {round}: {calls}");
            passed += 1;
        } else {
            assert!(calls >= whole + 2, "round {round}: {calls} calls");
        }
    }
    assert!(passed <= ROUNDS / 10, "{passed} draws of the narrow rule");
    assert!(drawn_wide >= ROUNDS * 3 * 9 / 10, "{drawn_wide} drawn");
}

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
    // A narrow rule sets wariness to `RULED_WARY_MOST` (15); about one answered draw in 256
    // lowers it by one.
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
