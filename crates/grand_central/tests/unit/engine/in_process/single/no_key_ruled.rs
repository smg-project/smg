//! A request that states no key of its place's sessions rule, under a
//! profile whose place one pick of its picker decides: the rule places no
//! such request, so the profile's own pick decides it where its maker says
//! it states none.

use super::{
    no_key::{answered_to, decided_for, engine_of, placing, Says},
    *,
};

/// The decisions a case asks of one list. A draw over eight workers
/// leaves one of them unpicked in 64 decisions once in about 640 runs,
/// and in 256 once in about 1e14.
const ROUNDS: u32 = 256;

/// The four assignments a rule states.
const ASSIGNMENTS: [Assignment; 4] = [
    Assignment::Delegate,
    Assignment::Random,
    Assignment::MinLoad,
    Assignment::MinGroup,
];

/// `preset`'s profile under the stock sessions rule with `assignment`, and
/// the rule's word of what it places. A gateway's routing settings write
/// such a rule for its sticky override, by `delegate` and `untold`.
fn ruled(preset: &str, assignment: Assignment, rule_placed: RulePlaced) -> PolicySpec {
    let mut document = PolicySpec::preset(preset).expect("a built-in preset");
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    document.view.headers.clone_from(&manual.view.headers);
    let rule = manual.bindings[0].sessions.clone();
    let mut rule = rule.expect("the stock rule");
    rule.assignment = assignment;
    rule.rule_placed = rule_placed;
    document.bindings[0].sessions = Some(rule);
    document.generation = 1;
    document
}

/// Under a sessions rule a request whose maker says it states no key is
/// decided by one pick of its profile's own picker: the place of a worker
/// of the list, with no request made and the maker asked once a decision.
/// So under each assignment a rule states, and under either word of what
/// the rule places. Round robin takes the list's turns in order, `random`
/// draws every worker over a run, and `passthrough` takes the first.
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

/// The list's one rotation. Under round robin and a rule that leaves a
/// new key to the profile (`delegate`), a request with no key and a
/// request with a new key, in turn, take the list's workers in one order:
/// each takes the list's next turn, as one policy's one counter hands
/// them out in a gateway's own selection. The first is answered a place
/// by one pick and the second is made and decided whole, and both turn
/// the list's own counter. Held at 3 workers, at 8 and at 64: under the
/// floor of a draw and over it. The order is held at every size ahead of
/// the count of places by one pick: the order stands with every request
/// decided whole too.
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

/// A request that states a key is its rule's, whatever its maker says of
/// it: the maker that says so is asked once and its request is made, and
/// each decision reads as the same key's does from a maker that does not
/// say, on an engine of its own. The key's first request is placed by its
/// profile and its next ones follow the pin.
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

/// A maker written before the word exists does not say whether its request
/// states a key: its request may state one. It is made and decided whole,
/// by its profile, as before: a pick the stages placed, with no session's
/// verdict.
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

/// Over a list no worker of which is ready the pick keeps nobody: each
/// request is asked its word once, made once and left to the whole pass,
/// which answers it as it answers a maker that does not say.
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

/// What asks more of a request with no key keeps the maker unasked and
/// the request made: a shadow beside the rule, and a profile whose stages
/// ask more than one pick.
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

/// A request with no key is never its rule's: where a stage of the
/// document takes a lease's words, the short road's pick is noted and
/// takes its lease, one that states no session, and the stages hear its
/// words as they hear the whole pass's. The document holds a second place
/// whose picker takes a lease's words.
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
