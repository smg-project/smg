//! For one-pick profiles under a sessions rule, the shortcut needs an explicit answer of no key.

use super::{
    no_key::{answered_to, decided_for, engine_of, placing, Says},
    *,
};

/// With eight workers, about one run in 640 misses a worker in 64 draws, versus one in 1e14 at 256.
const ROUNDS: u32 = 256;

const ASSIGNMENTS: [Assignment; 4] = [
    Assignment::Delegate,
    Assignment::Random,
    Assignment::MinLoad,
    Assignment::MinGroup,
];

/// The gateway's sticky override uses `Delegate` and `Untold`.
fn ruled(preset: &str, assignment: Assignment, rule_placed: RulePlaced) -> PolicySpec {
    let mut document = PolicySpec::preset(preset).expect("a built-in preset");
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    document.view.headers.clone_from(&manual.view.headers);
    let rule = manual.rule(0).cloned();
    let mut rule = rule.expect("the stock rule");
    rule.assignment = assignment;
    rule.rule_placed = rule_placed;
    document.set_rule(0, Some(rule));
    document.generation = 1;
    document
}

#[test]
fn a_request_with_no_key_under_a_rule_is_its_profiles_one_pick_with_none_made() {
    for preset in ["round_robin", "random", "passthrough"] {
        for assignment in ASSIGNMENTS {
            for rule_placed in [RulePlaced::Untold, RulePlaced::Told] {
                let case = format!("{preset} under {assignment:?}, {rule_placed:?}");
                let engine = engine_of(&ruled(preset, assignment, rule_placed));
                let list = pool(8);
                let members = PublishedList::new(Arc::clone(&list));
                let says = Says::of(request(), &members, false);
                let mut places = Vec::new();
                for round in 1..=ROUNDS {
                    let place = match answered_to(&engine, &says) {
                        Decided::Alone(pick) => pick.place as usize,
                        Decided::Whole(decided, _) => panic!("{case}: a place, not {decided:?}"),
                    };
                    places.push(place);
                    assert_eq!(says.asked.get(), round, "{case}: asked once a decision");
                }
                assert_eq!(says.asks.made.get(), 0, "{case}: no request is made");
                let mut picked = [0_u32; 8];
                for &place in &places {
                    picked[place] += 1;
                }
                match preset {
                    "round_robin" => {
                        let turns: Vec<usize> = (0..ROUNDS as usize)
                            .map(|turn| (places[0] + turn) % 8)
                            .collect();
                        assert_eq!(places, turns, "{case}: the list's turns");
                    }
                    "random" => {
                        assert!(picked.iter().all(|&picks| picks > 0), "{case}: {picked:?}");
                    }
                    _ => assert_eq!(picked[0], ROUNDS, "{case}: the first worker"),
                }
            }
        }
    }
}

/// As in gateway selection, both paths must share the list's round-robin counter under `Delegate`.
/// Check order independently of shortcut use on both sides of the draw threshold.
#[test]
fn a_request_with_no_key_and_a_new_key_take_turns_of_one_rotation() {
    let sizes = [3_usize, 8, 64];
    let mut alone = [0_usize; 3];
    for (workers, alone) in sizes.into_iter().zip(&mut alone) {
        let document = ruled("round_robin", Assignment::Delegate, RulePlaced::Untold);
        let engine = engine_of(&document);
        let list = pool(workers);
        let members = PublishedList::new(Arc::clone(&list));
        let keys: Vec<String> = (0..workers).map(|at| format!("key-{at}")).collect();
        let order: Vec<usize> = (0..2 * workers)
            .map(|turn| {
                if turn % 2 == 0 {
                    let says = Says::of(request(), &members, false);
                    return match answered_to(&engine, &says) {
                        Decided::Alone(pick) => {
                            *alone += 1;
                            pick.place as usize
                        }
                        Decided::Whole(decided, _) => placing(&decided).0 as usize,
                    };
                }
                let mut keyed = request();
                keyed.facts.session_key = Identity::plain(&keys[turn / 2]);
                let says = Says::of(keyed, &members, true);
                placing(&decided_for(&engine, &says)).0 as usize
            })
            .collect();
        let first = order[0];
        let turns: Vec<usize> = (0..2 * workers)
            .map(|turn| (first + turn) % workers)
            .collect();
        assert_eq!(order, turns, "{workers} workers: one rotation");
    }
    assert_eq!(
        alone, sizes,
        "each request with no key: a place by one pick"
    );
}

/// With `Delegate`, announcing a key must not change its initial placement or later pin.
#[test]
fn a_request_that_states_a_key_under_such_a_rule_stays_its_rules() {
    for preset in ["round_robin", "random"] {
        let document = ruled(preset, Assignment::Delegate, RulePlaced::Untold);
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let mut keyed = request();
        keyed.facts.session_key = Identity::plain("conversation-a");
        let said = {
            let engine = engine_of(&document);
            let says = Says::of(keyed, &members, true);
            let placed: Vec<_> = (0..4)
                .map(|_| placing(&decided_for(&engine, &says)))
                .collect();
            assert_eq!((says.asked.get(), says.asks.made.get()), (4, 4), "{preset}");
            placed
        };
        let silent = {
            let engine = engine_of(&document);
            let asks = Asks::of(keyed, Some(&members));
            let placed: Vec<_> = (0..4).map(|_| placing(&decided(&engine, &asks))).collect();
            assert_eq!(asks.made.get(), 4, "{preset}");
            placed
        };
        assert_eq!(said, silent, "{preset}");
        let pinned = said.iter().all(|&(place, _, _)| place == said[0].0);
        assert!(pinned, "{preset}: the key keeps its worker: {said:?}");
    }
}

/// A silent maker may supply a key.
#[test]
fn a_maker_that_does_not_say_is_made_and_decided_whole() {
    let engine = engine_of(&ruled(
        "round_robin",
        Assignment::Delegate,
        RulePlaced::Untold,
    ));
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let asks = Asks::of(request(), Some(&members));
    for round in 1..=4 {
        let whole = decided(&engine, &asks);
        let (_, verdict, by) = placing(&whole);
        assert_eq!((verdict, by), (SessionVerdict::None, PlacedBy::Stages));
        assert_eq!(asks.made.get(), round, "made for every decision");
    }
}

#[test]
fn a_list_with_nobody_ready_under_a_rule_takes_the_whole_pass() {
    let document = ruled("round_robin", Assignment::Delegate, RulePlaced::Untold);
    let list = pool(8);
    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let says = Says::of(request(), &members, false);
    let said = decided_for(&engine_of(&document), &says);
    assert_eq!((says.asked.get(), says.asks.made.get()), (1, 1));
    let asks = Asks::of(request(), Some(&members));
    let silent = decided(&engine_of(&document), &asks);
    assert_eq!(
        format!("{:?}", said.decision),
        format!("{:?}", silent.decision)
    );
}

/// A shadow or stages needing more than one pick require building even an unkeyed request.
#[test]
fn no_ruled_place_that_asks_more_asks_the_maker() {
    let delegate = Assignment::Delegate;
    let mut shadowed = ruled("round_robin", delegate, RulePlaced::Untold);
    let twin = PolicySpec::preset("random").expect("a built-in preset");
    let twin = twin.profiles.into_values().next().expect("its profile");
    shadowed.profiles.insert("twin".into(), twin);
    shadowed.bindings[0].shadow = Some(ShadowSpec::Profile("twin".into()));
    let documents = [
        ("a shadow", shadowed),
        (
            "a pick of two",
            ruled("power_of_two", delegate, RulePlaced::Untold),
        ),
        (
            "a scorer",
            ruled("least_load", delegate, RulePlaced::Untold),
        ),
    ];
    let list = pool(8);
    for (what, document) in &documents {
        let engine = engine_of(document);
        let members = PublishedList::new(Arc::clone(&list));
        let says = Says::of(request(), &members, false);
        let decided = decided_for(&engine, &says);
        assert!(decided.decision.pick().is_some(), "{what}: a pick");
        assert_eq!(
            (says.asked.get(), says.asks.made.get()),
            (0, 1),
            "{what}: not asked, and made"
        );
    }
}

/// Even a picker on another binding can require lease events. The unkeyed pick carries no session.
#[test]
fn a_request_with_no_key_under_a_rule_is_told_to_the_stages() {
    for rule_placed in [RulePlaced::Told, RulePlaced::Untold] {
        let (stages, _) = hearing_stages();
        let mut document = ruled("round_robin", Assignment::Delegate, rule_placed);
        let heard = PolicySpec::preset("random").expect("a built-in preset");
        let mut heard = heard.profiles.into_values().next().expect("its profile");
        heard.pick = "hears".into();
        document.profiles.insert("heard".into(), heard);
        let mut binding = document.bindings[0].clone();
        binding.matcher.model = "heard-*".to_owned();
        binding.profile = Some("heard".into());
        binding.sessions = None;
        document.bindings.insert(0, binding);
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        let engine = InProcess::new(spec.expect("the stages hold the picker"));

        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let says = Says::of(request(), &members, false);
        let short = decided_for(&engine, &says);
        assert_eq!(says.asks.made.get(), 0, "{rule_placed:?}: noted, none made");
        let asks = Asks::of(request(), Some(&members));
        let whole = decided(&engine, &asks);
        for (road, decided) in [("the short road", &short), ("the whole pass", &whole)] {
            let case = format!("{rule_placed:?}, {road}");
            let (_, verdict, by) = placing(decided);
            assert_eq!(
                (verdict, by),
                (SessionVerdict::None, PlacedBy::Stages),
                "{case}"
            );
            let hear = lease_events::stages_hear(&decided.decision, Side::Single);
            assert!(hear, "{case}: the stages hear its words");
            let lease = decided.lease.as_ref().expect("a lease").lease;
            assert_eq!(lease.session, Session::NONE, "{case}");
            assert_eq!(lease.session_verdict, SessionVerdict::None, "{case}");
        }
    }
}
