//! A request that states no key of its place's sessions rule, under a rule
//! whose assignment is `random`: one pick decides it, where its maker says
//! it states none.

use super::*;

/// A request stated ahead whose maker says whether it states a key of its
/// place's sessions rule, and how many times the engine asked it.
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

/// What the one entry answers the request of `says`.
pub(super) fn answered_to(engine: &InProcess, says: &Says<'_>) -> Decided {
    let decided = engine.decide_under(GatewayId::LOCAL, says, Instant::now());
    decided.expect("an answer")
}

/// The whole decision the entry answers the request of `says`: no place.
pub(super) fn decided_for(engine: &InProcess, says: &Says<'_>) -> DecideOutcome {
    match answered_to(engine, says) {
        Decided::Whole(decided, _) => decided,
        Decided::Alone(pick) => panic!("a whole decision, not {pick:?}"),
    }
}

/// The `manual` preset with `assignment` as its rule's, and the rule's
/// word of what it places.
fn manual(assignment: Assignment, rule_placed: RulePlaced) -> PolicySpec {
    let mut document = PolicySpec::preset("manual").expect("a built-in preset");
    document.generation = 1;
    let rule = document.bindings[0].sessions.as_mut();
    let rule = rule.expect("the stock rule");
    rule.assignment = assignment;
    rule.rule_placed = rule_placed;
    document
}

pub(super) fn engine_of(document: &PolicySpec) -> InProcess {
    InProcess::new(AppliedSpec::validate(document).expect("the document validates"))
}

/// What a decision's pick says of its placing: where its first target
/// stands in the list, the session verdict and who placed it.
pub(super) fn placing(decided: &DecideOutcome) -> (u32, SessionVerdict, PlacedBy) {
    let pick = decided.decision.pick().expect("a pick");
    let first = pick.targets.first().expect("a target");
    (first.position, pick.session_verdict, pick.placed_by())
}

/// Under the `manual` preset a request whose maker says it states no key
/// is decided by one pick: the place of a worker of the list, with no
/// request made. The maker is asked once a decision. The draw is the
/// calling thread's own: one seed names many workers, and every worker is
/// drawn over a run.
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

/// The pick is the `random` picker's draws over the list. A draw that
/// lands on a worker that is not ready is made again, eight draws at most,
/// so with one worker of eight not ready nearly every request is answered
/// a place with none made. A request whose draws all landed on that worker
/// is made and takes the whole pass. Neither road names the worker that is
/// not ready, and every ready worker is named over a run.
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
    // One draw alone lands on that worker 64 times of 512.
    assert!(whole < 8, "{whole} requests took the whole pass");
    assert_eq!(says.asks.made.get(), whole, "made for the whole pass alone");
    assert_eq!(picked[3], 0, "a worker that is not ready is not picked");
    let ready = picked.iter().enumerate().filter(|&(at, _)| at != 3);
    assert!(ready.clone().all(|(_, &picks)| picks > 0), "{picked:?}");
}

/// Draws that all land on workers that are not ready pick nobody: the
/// request is made and takes the whole pass, which draws among the workers
/// its filters keep. Its answer is the one the whole pass gives the same
/// request from a maker that does not say, field for field. With one
/// worker of 64 ready most requests go so, and both roads name that worker
/// alone.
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

/// Over a list no worker of which is ready every draw picks nobody: each
/// request is asked its word once, made once and left to the whole pass,
/// which answers it as it answers a maker that does not say.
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

/// A maker written before the word exists does not say whether its request
/// states a key: its request may state one. It is made and decided as
/// before, by the assignment's draw from the decision's seed over the rows
/// the filters keep: one seed names one worker, the survivors are counted
/// and the alternates named.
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

/// A request that states a key is its rule's, whatever its maker says of
/// it: the maker that says so is asked once and its request is made, and
/// each decision reads as the same key's does from a maker that does not
/// say, on an engine of its own.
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

/// One pick decides such a request under the assignment `random` alone.
/// Under `min_load` and `min_group` the assignment reads every row the
/// filters keep, and under `delegate` and under no rule such a picker's
/// profile reads them too. A shadow runs beside a whole decision, and a
/// profile that leaves a health test out is not one pick's. Nor is the
/// profile of a picker that places by its own pick, under the same rule:
/// no assignment places its request. Under each the maker is not asked
/// and its request is made.
#[test]
fn no_other_place_of_such_a_picker_asks_the_maker() {
    let told = RulePlaced::Told;
    let mut unruled = manual(Assignment::Random, told);
    unruled.bindings[0].sessions = None;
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

/// A request with no key is never its rule's, whoever placed it: under
/// `rule_placed: told` and under `untold` its pick reads as the stages',
/// so its lease's words are told to them, on the short road as on the
/// whole pass. The document holds a second place whose picker takes a
/// lease's words, so the short road's pick is noted and takes its lease:
/// one that states no session.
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

/// A request stated ahead says the word of itself: its facts state a key
/// or none, whatever the document.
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
