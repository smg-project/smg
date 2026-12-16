//! When the maker rules out a key, `manual` can use the calling thread's random draws.
//! Its full pass for unkeyed requests draws among survivors using the decision seed.

use super::*;

pub(super) struct Says<'a> {
    pub(super) asks: Asks<'a>,
    states: bool,
    pub(super) asked: Cell<u32>,
}

impl<'a> Says<'a> {
    pub(super) fn of(request: Request<'a>, members: &'a PublishedList, states: bool) -> Self {
        Self {
            asks: Asks::of(request, Some(members)),
            states,
            asked: Cell::new(0),
        }
    }
}

impl RequestMaker for Says<'_> {
    fn model(&self) -> &str {
        self.asks.model()
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        self.asks.make(spec)
    }

    fn plain(&self) -> Option<Plain> {
        self.asks.plain()
    }

    fn states_session_key(&self, _: &AppliedSpec) -> bool {
        self.asked.set(self.asked.get() + 1);
        self.states
    }
}

impl LendsLists for Says<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.asks.members
    }
}

pub(super) fn answered_to(engine: &InProcess, says: &Says<'_>) -> Decided {
    let decided = engine.decide_under(GatewayId::LOCAL, says, Instant::now());
    decided.expect("an answer")
}

pub(super) fn decided_for(engine: &InProcess, says: &Says<'_>) -> DecideOutcome {
    match answered_to(engine, says) {
        Decided::Whole(decided, _) => decided,
        Decided::Alone(pick) => panic!("a whole decision, not {pick:?}"),
    }
}

fn manual(assignment: Assignment, rule_placed: RulePlaced) -> PolicySpec {
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    document.generation = 1;
    let rule = document.rule_mut(0);
    let rule = rule.expect("the stock rule");
    rule.assignment = assignment;
    rule.rule_placed = rule_placed;
    document
}

pub(super) fn engine_of(document: &PolicySpec) -> InProcess {
    InProcess::new(AppliedSpec::validate(document).expect("the document validates"))
}

pub(super) fn placing(decided: &DecideOutcome) -> (u32, SessionVerdict, PlacedBy) {
    let pick = decided.decision.pick().expect("a pick");
    let first = pick.targets.first().expect("a target");
    (first.position, pick.session_verdict, pick.placed_by())
}

#[test]
fn a_request_with_no_key_is_decided_by_one_pick_with_none_made() {
    let engine = preset("manual");
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let says = Says::of(request(), &members, false);
    let mut picked = [0_u32; 8];
    for round in 1..=256 {
        let place = match answered_to(&engine, &says) {
            Decided::Alone(pick) => pick.place as usize,
            Decided::Whole(decided, _) => panic!("round {round}: a place, not {decided:?}"),
        };
        picked[place] += 1;
        assert_eq!(says.asked.get(), round, "asked once a decision");
    }
    assert_eq!(says.asks.made.get(), 0, "no request is made");
    assert!(picked.iter().all(|&picks| picks > 0), "{picked:?}");
}

/// With one worker in eight unready, a single draw would miss about 64 times in 512.
/// The shortcut allows up to eight draws before falling back to the full pass.
#[test]
fn a_draw_that_lands_on_a_worker_not_ready_is_made_again() {
    let engine = preset("manual");
    let list = pool(8);
    list[3].set_status(WorkerStatus::NotReady);
    let members = PublishedList::new(Arc::clone(&list));
    let says = Says::of(request(), &members, false);
    let mut picked = [0_u32; 8];
    let mut whole = 0;
    for round in 1..=512 {
        let place = match answered_to(&engine, &says) {
            Decided::Alone(pick) => pick.place as usize,
            Decided::Whole(decided, _) => {
                whole += 1;
                placing(&decided).0 as usize
            }
        };
        picked[place] += 1;
        assert_eq!(says.asked.get(), round, "asked once a decision");
    }
    assert!(whole < 8, "{whole} requests took the whole pass");
    assert_eq!(says.asks.made.get(), whole, "made for the whole pass alone");
    assert_eq!(picked[3], 0, "a worker that is not ready is not picked");
    let ready = picked.iter().enumerate().filter(|&(at, _)| at != 3);
    assert!(ready.clone().all(|(_, &picks)| picks > 0), "{picked:?}");
}

/// One ready worker in 64 makes fallback likely while still allowing a direct pick.
#[test]
fn draws_that_all_miss_leave_the_request_to_the_whole_pass() {
    let engine = preset("manual");
    let list = pool(64);
    for worker in list.iter().skip(1) {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let says = Says::of(request(), &members, false);
    let asks = Asks::of(request(), Some(&members));
    let silent = decided(&engine, &asks).decision;
    let (mut alone, mut whole) = (0, 0);
    for round in 1..=256 {
        let place = match answered_to(&engine, &says) {
            Decided::Alone(pick) => {
                alone += 1;
                pick.place
            }
            Decided::Whole(decided, _) => {
                whole += 1;
                assert_eq!(decided.decision, silent, "round {round}: the whole pass's");
                placing(&decided).0
            }
        };
        assert_eq!(place, 0, "round {round}: the one ready worker");
    }
    assert!(alone > 0 && whole > 0, "{alone} places, {whole} whole");
    assert_eq!(says.asks.made.get(), whole, "made for the whole pass alone");
}

#[test]
fn a_list_with_nobody_ready_takes_the_whole_pass() {
    let engine = preset("manual");
    let list = pool(8);
    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let says = Says::of(request(), &members, false);
    let asks = Asks::of(request(), Some(&members));
    let silent = decided(&engine, &asks).decision;
    for round in 1..=16 {
        let said = decided_for(&engine, &says).decision;
        assert_eq!(said, silent, "round {round}: as a maker that does not say");
        assert_eq!((says.asked.get(), says.asks.made.get()), (round, round));
    }
}

#[test]
fn a_maker_that_does_not_say_is_decided_as_before() {
    let engine = preset("manual");
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let asks = Asks::of(request(), Some(&members));
    let first = decided(&engine, &asks);
    let pick = first.decision.pick().expect("a pick");
    assert_eq!(pick.trace.survivors.get(), Some(8));
    assert!(pick.targets.len() > 1, "its alternates");
    let named = placing(&first);
    assert_eq!((named.1, named.2), (SessionVerdict::None, PlacedBy::Stages));
    for _ in 0..16 {
        assert_eq!(
            placing(&decided(&engine, &asks)),
            named,
            "one seed, one worker"
        );
    }
    assert_eq!(asks.made.get(), 17, "made for every decision");
}

#[test]
fn a_request_that_states_a_key_stays_its_rules() {
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let mut keyed = request();
    keyed.facts.session_key = Identity::plain("conversation-a");
    let said = {
        let engine = preset("manual");
        let says = Says::of(keyed, &members, true);
        let placed: Vec<_> = (0..4)
            .map(|_| placing(&decided_for(&engine, &says)))
            .collect();
        assert_eq!((says.asked.get(), says.asks.made.get()), (4, 4));
        placed
    };
    let silent = {
        let engine = preset("manual");
        let asks = Asks::of(keyed, Some(&members));
        let placed: Vec<_> = (0..4).map(|_| placing(&decided(&engine, &asks))).collect();
        placed
    };
    assert_eq!(said, silent);
    assert!(
        said.iter().any(|&(_, _, by)| by == PlacedBy::Rule),
        "the rule places its key: {said:?}"
    );
}

/// `min_load` and `min_group` read all survivors, as does `manual` with `delegate` or no rule.
/// A shadow, missing health filter or picker bypassing assignment also blocks this shortcut.
#[test]
fn no_other_place_of_such_a_picker_asks_the_maker() {
    let told = RulePlaced::Told;
    let mut unruled = manual(Assignment::Random, told);
    unruled.set_rule(0, None);
    let mut shadowed = manual(Assignment::Random, told);
    let twin = PolicySpec::preset("random").expect("a built-in preset");
    let twin = twin.profiles.into_values().next().expect("its profile");
    shadowed.profiles.insert("twin".into(), twin);
    shadowed.bindings[0].shadow = Some(ShadowSpec::Profile("twin".into()));
    let mut unfiltered = manual(Assignment::Random, told);
    let profile = unfiltered.profiles.get_mut("manual");
    profile.expect("the preset's profile").filter = vec!["healthy".into(), "not-tried".into()];
    let documents = [
        ("min_load", manual(Assignment::MinLoad, told)),
        ("min_group", manual(Assignment::MinGroup, told)),
        ("delegate", manual(Assignment::Delegate, told)),
        ("no rule", unruled),
        ("a shadow", shadowed),
        ("a health test left out", unfiltered),
    ];
    let mut engines: Vec<_> = documents
        .iter()
        .map(|(what, document)| (*what, engine_of(document)))
        .collect();
    let (stages, _) = hearing_stages();
    let mut picked = manual(Assignment::Random, told);
    let profile = picked.profiles.get_mut("manual");
    profile.expect("the preset's profile").pick = "hears".into();
    let spec = AppliedSpec::validate_in(&picked, &stages, &[]);
    let engine = InProcess::new(spec.expect("the stages hold the picker"));
    engines.push(("a picker that places by its own pick", engine));

    let list = pool(8);
    for (what, engine) in &engines {
        let members = PublishedList::new(Arc::clone(&list));
        let says = Says::of(request(), &members, false);
        let decided = decided_for(engine, &says);
        assert!(decided.decision.pick().is_some(), "{what}: a pick");
        assert_eq!(
            (says.asked.get(), says.asks.made.get()),
            (0, 1),
            "{what}: not asked, and made"
        );
    }
}

/// A picker on another binding requires a lease here. The stages hear events even under `Untold`.
#[test]
fn a_request_with_no_key_is_told_to_the_stages_under_either_word_of_its_rule() {
    for rule_placed in [RulePlaced::Told, RulePlaced::Untold] {
        let (stages, _) = hearing_stages();
        let mut document = manual(Assignment::Random, rule_placed);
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

/// A prebuilt request reports key presence from its facts regardless of the spec.
#[test]
fn a_request_stated_ahead_says_whether_it_states_a_key() {
    let document = manual(Assignment::Random, RulePlaced::Told);
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    assert!(!request().states_session_key(&spec));
    let mut keyed = request();
    keyed.facts.session_key = Identity::hashed(9);
    assert!(keyed.states_session_key(&spec));
    keyed.facts.session_key = Identity::plain("conversation-a");
    assert!(keyed.states_session_key(&spec));
}
