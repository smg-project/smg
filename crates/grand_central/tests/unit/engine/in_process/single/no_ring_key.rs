//! A request that states no key a hash ring places by, at a place whose one
//! scorer is the ring keyed by a key's own text: one pick decides it, where
//! its maker says it states no session's key and no client's value.

use super::*;
use crate::document::spec::{BoundedLoadParams, ConsistentHashParams};

/// A request stated ahead whose maker says whether it states a session's
/// key and, where it says that word too, whether it states a client's
/// value, and how many times the engine asked each.
struct Says<'a> {
    asks: Asks<'a>,
    session: bool,
    /// None for a maker that says the session's word alone: the client's
    /// word then answers as the trait's own does.
    client: Option<bool>,
    asked: Cell<(u32, u32)>,
}

impl<'a> Says<'a> {
    /// A maker that says the request states neither.
    fn neither(request: Request<'a>, members: &'a PublishedList) -> Self {
        Self::of(request, members, false, Some(false))
    }

    fn of(
        request: Request<'a>,
        members: &'a PublishedList,
        session: bool,
        client: Option<bool>,
    ) -> Self {
        Self {
            asks: Asks::of(request, Some(members)),
            session,
            client,
            asked: Cell::new((0, 0)),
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
        let (session, client) = self.asked.get();
        self.asked.set((session + 1, client));
        self.session
    }

    fn states_client_key(&self, _: &AppliedSpec) -> bool {
        let (session, client) = self.asked.get();
        self.asked.set((session, client + 1));
        self.client.unwrap_or(true)
    }
}

impl LendsLists for Says<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.asks.members
    }
}

/// What the one entry answers the request of `says`.
fn answered_to(engine: &InProcess, says: &Says<'_>) -> Decided {
    let decided = engine.decide_under(GatewayId::LOCAL, says, Instant::now());
    decided.expect("an answer")
}

/// The whole decision the entry answers the request of `says`: no place.
fn decided_for(engine: &InProcess, says: &Says<'_>) -> DecideOutcome {
    match answered_to(engine, says) {
        Decided::Whole(decided, _) => decided,
        Decided::Alone(pick) => panic!("a whole decision, not {pick:?}"),
    }
}

/// Where a decision's first target stands in the list.
fn first_place(decided: &DecideOutcome) -> usize {
    let pick = decided.decision.pick().expect("a pick");
    pick.targets.first().expect("a target").position as usize
}

/// The `consistent_hashing` preset, and its one profile.
fn ring() -> PolicySpec {
    let mut document = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    document.generation = 1;
    document
}

fn engine_of(document: &PolicySpec) -> InProcess {
    InProcess::new(AppliedSpec::validate(document).expect("the document validates"))
}

fn ring_settings() -> [(&'static str, PolicySpec, bool); 3] {
    let with_score = |score| {
        let mut document = ring();
        let profile = document.profiles.get_mut("consistent_hashing");
        profile.expect("the ring profile").score = vec![score];
        document
    };
    let disabled = serde_json::from_str(
        r#"{"consistent-hash":{"weight":2,"session_key_keeps_overloaded_owner":false}}"#,
    )
    .expect("a weighted ring");
    [
        ("omitted", with_score("consistent-hash".into()), true),
        ("false", with_score(disabled), false),
        ("true", ring(), true),
    ]
}

/// A fixed request seed still gives each worker its share of the thread's draws.
#[test]
fn a_ring_request_with_no_key_is_decided_by_one_pick_with_none_made() {
    const SHARE: u32 = 256;
    for (setting, document, _) in ring_settings() {
        let engine = engine_of(&document);
        for workers in [8_u32, 64, 512] {
            let members = PublishedList::new(pool(workers as usize));
            let says = Says::neither(request(), &members);
            let mut picked = vec![0_u32; workers as usize];
            for round in 1..=workers * SHARE {
                let answer = answered_to(&engine, &says);
                assert_eq!(says.asked.get(), (round, round), "{setting}");
                let Decided::Alone(pick) = answer else {
                    panic!("{setting} at {workers} workers required a whole decision");
                };
                picked[pick.place as usize] += 1;
            }
            assert_eq!(says.asks.made.get(), 0, "{setting}");
            // Eight standard deviations for a binomial count with mean SHARE.
            let band = (64 * SHARE * (workers - 1) / workers).isqrt();
            for (place, count) in picked.into_iter().enumerate() {
                assert!(
                    count.abs_diff(SHARE) <= band,
                    "{setting} at {workers} workers, place {place} got {count}"
                );
            }
        }
    }
}

#[test]
fn the_ring_overload_setting_applies_only_to_session_keys() {
    for (setting, document, keeps) in ring_settings() {
        let engine = engine_of(&document);
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let mut keyed = request();
        keyed.facts.session_key = Identity::plain("conversation-a");
        let mut client = request();
        client.facts.client_key = keyed.facts.ring_key();
        let session = Says::of(keyed, &members, true, None);
        let client = Says::of(client, &members, false, Some(true));
        let owner = first_place(&decided_for(&engine, &session));
        let client_owner = first_place(&decided_for(&engine, &client));
        assert_eq!(client_owner, owner, "{setting}");
        assert!(list[owner].set_overloaded(true), "{setting}");
        let next = first_place(&decided_for(&engine, &client));
        assert_ne!(next, owner, "{setting}");
        assert_eq!(
            first_place(&decided_for(&engine, &session)),
            if keeps { owner } else { next },
            "{setting}"
        );
        assert_eq!(session.asked.get(), (2, 0), "{setting}");
        assert_eq!(client.asked.get(), (2, 2), "{setting}");
    }
}

/// Draws that all land on workers that are not ready pick nobody: the
/// request is made and takes the whole pass, where the ring ranks no row
/// and the picker draws among the workers the filters keep. Its answer is
/// the one the whole pass gives the same request from a maker that does
/// not say, field for field. With one worker of 64 ready most requests go
/// so, and both roads name that worker alone.
#[test]
fn ring_draws_that_all_miss_leave_the_request_to_the_whole_pass() {
    let engine = preset("consistent_hashing");
    let list = pool(64);
    for worker in list.iter().skip(1) {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let says = Says::neither(request(), &members);
    let asks = Asks::of(request(), Some(&members));
    let silent = decided(&engine, &asks).decision;
    let (mut alone, mut whole) = (0, 0);
    for round in 1..=256 {
        let place = match answered_to(&engine, &says) {
            Decided::Alone(pick) => {
                alone += 1;
                pick.place as usize
            }
            Decided::Whole(decided, _) => {
                whole += 1;
                assert_eq!(decided.decision, silent, "round {round}: the whole pass's");
                first_place(&decided)
            }
        };
        assert_eq!(place, 0, "round {round}: the one ready worker");
    }
    assert!(alone > 0 && whole > 0, "{alone} places, {whole} whole");
    assert_eq!(says.asks.made.get(), whole, "made for the whole pass alone");
}

/// Over a list no worker of which is ready every draw picks nobody: each
/// request is asked its two words once, made once and left to the whole
/// pass, which answers it as it answers a maker that does not say.
#[test]
fn a_ring_list_with_nobody_ready_takes_the_whole_pass() {
    let engine = preset("consistent_hashing");
    let list = pool(8);
    for worker in list.iter() {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let says = Says::neither(request(), &members);
    let asks = Asks::of(request(), Some(&members));
    let silent = decided(&engine, &asks).decision;
    for round in 1..=16 {
        let said = decided_for(&engine, &says).decision;
        assert_eq!(said, silent, "round {round}: as a maker that does not say");
        assert_eq!(says.asked.get(), (round, round));
        assert_eq!(says.asks.made.get(), round);
    }
}

/// A maker written before the words exist says neither: its request may
/// state a key. It is made and decided as before, by the picker's draw
/// from the decision's seed over the rows the filters keep: one seed names
/// one worker, the survivors are counted and the alternates named. So is
/// the request of a maker that says the session's word alone: the
/// client's word it does not say reads as a value stated.
#[test]
fn a_ring_maker_that_does_not_say_is_decided_as_before() {
    let engine = preset("consistent_hashing");
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let asks = Asks::of(request(), Some(&members));
    let first = decided(&engine, &asks);
    let pick = first.decision.pick().expect("a pick");
    assert_eq!(pick.trace.survivors.get(), Some(8));
    assert!(pick.targets.len() > 1, "its alternates");
    for _ in 0..16 {
        let again = decided(&engine, &asks);
        assert_eq!(again.decision, first.decision, "one seed, one worker");
    }
    assert_eq!(asks.made.get(), 17, "made for every decision");

    let says = Says::of(request(), &members, false, None);
    for round in 1..=16 {
        let said = decided_for(&engine, &says);
        assert_eq!(said.decision, first.decision, "round {round}");
        assert_eq!(says.asked.get(), (round, round));
        assert_eq!(says.asks.made.get(), round);
    }
}

/// A request that states a session's key stays the ring's, and so does one
/// that states a client's value alone, whatever its maker says of it. The
/// maker of the first is asked the session's word and no other, the maker
/// of the second both, and each request is made. Each decision reads as
/// the same request's does from a maker that does not say, on an engine of
/// its own: the key's worker, every time.
#[test]
fn a_request_that_states_a_key_stays_the_rings() {
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let mut by_session = request();
    by_session.facts.session_key = Identity::plain("conversation-a");
    let mut by_client = request();
    by_client.facts.client_key = 0x00C1_1E47;
    let cases = [
        ("a session's key", by_session, true, None, (1, 0)),
        ("a client's value", by_client, false, Some(true), (1, 1)),
    ];
    for (what, keyed, session, client, asks_a_decision) in cases {
        let said = {
            let engine = preset("consistent_hashing");
            let says = Says::of(keyed, &members, session, client);
            let placed: Vec<_> = (0..4)
                .map(|_| decided_for(&engine, &says).decision)
                .collect();
            let (first, second) = asks_a_decision;
            assert_eq!(says.asked.get(), (4 * first, 4 * second), "{what}");
            assert_eq!(says.asks.made.get(), 4, "{what}: made");
            placed
        };
        let silent = {
            let engine = preset("consistent_hashing");
            let asks = Asks::of(keyed, Some(&members));
            let placed: Vec<_> = (0..4).map(|_| decided(&engine, &asks).decision).collect();
            placed
        };
        assert_eq!(said, silent, "{what}");
        let places: Vec<_> = said
            .iter()
            .map(|decision| {
                let pick = decision.pick().expect("a pick");
                pick.targets.first().expect("a target").position
            })
            .collect();
        assert!(
            places.iter().all(|&place| place == places[0]),
            "{what}: {places:?}"
        );
    }
    // The two keys are placed by the ring, not by one draw of a seed: a
    // request with neither goes elsewhere for some key.
    let engine = preset("consistent_hashing");
    let mut owners = BTreeSet::new();
    for key in 1..=32_u64 {
        let mut keyed = request();
        keyed.facts.client_key = key;
        let asks = Asks::of(keyed, Some(&members));
        owners.insert(first_place(&decided(&engine, &asks)));
    }
    assert!(
        owners.len() > 1,
        "the ring places a client's value: {owners:?}"
    );
}

/// One pick decides such a request under that one shape of profile alone,
/// at a place that asks nothing beside it. Under a sessions rule, a shadow,
/// a health test left out, the prefix form, a bounded load, a second
/// scorer and another picker the maker is not asked and its request is
/// made.
#[test]
fn no_other_place_of_a_ring_asks_the_maker() {
    let profile = |document: &mut PolicySpec| {
        let profile = document.profiles.get_mut("consistent_hashing");
        profile.expect("the preset's profile").clone()
    };
    // A rule under a `view.routing_key` block takes its key from the block's
    // sources and names no header of its own.
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    let mut rule = manual.rule(0).cloned().expect("its rule");
    rule.sticky_header = String::new();
    rule.headers = Vec::new();
    let mut ruled = ring();
    ruled.set_rule(0, Some(rule));
    let mut shadowed = ring();
    let twin = PolicySpec::preset("random").expect("a built-in preset");
    let twin = twin.profiles.into_values().next().expect("its profile");
    shadowed.profiles.insert("twin".into(), twin);
    shadowed.bindings[0].shadow = Some(ShadowSpec::Profile("twin".into()));
    let mut unfiltered = ring();
    let mut changed = profile(&mut unfiltered);
    changed.filter = vec!["healthy".into(), "not-tried".into()];
    unfiltered
        .profiles
        .insert("consistent_hashing".into(), changed);
    let mut prefixed = PolicySpec::preset("prefix_hash").expect("a built-in preset");
    prefixed.generation = 1;
    let mut bounded = ring();
    let mut changed = profile(&mut bounded);
    let rule = ConsistentHashParams {
        bounded_load: Some(BoundedLoadParams::default()),
        ..ConsistentHashParams::default()
    };
    changed.score = vec![ScoreStage::ConsistentHash(rule).into()];
    bounded
        .profiles
        .insert("consistent_hashing".into(), changed);
    let mut second = ring();
    let mut changed = profile(&mut second);
    changed.score = vec!["consistent-hash".into(), "least-load".into()];
    second.profiles.insert("consistent_hashing".into(), changed);
    let mut drawn = ring();
    let mut changed = profile(&mut drawn);
    changed.score = vec!["consistent-hash".into()];
    changed.pick = "random".into();
    drawn.profiles.insert("consistent_hashing".into(), changed);
    let documents = [
        ("a sessions rule", ruled),
        ("a shadow", shadowed),
        ("a health test left out", unfiltered),
        ("the prefix form", prefixed),
        ("a bounded load", bounded),
        ("a second scorer", second),
        ("another picker", drawn),
    ];
    let list = pool(8);
    for (what, document) in &documents {
        let engine = engine_of(document);
        let members = PublishedList::new(Arc::clone(&list));
        let says = Says::neither(request(), &members);
        let decided = decided_for(&engine, &says);
        assert!(decided.decision.pick().is_some(), "{what}: a pick");
        assert_eq!(says.asked.get(), (0, 0), "{what}: not asked");
        assert_eq!(says.asks.made.get(), 1, "{what}: made");
    }
}

/// What the place owes its engine reads as the whole pass's. The document
/// holds a second place whose picker takes a lease's words, so the short
/// road's pick is noted and takes its lease: one that states no session,
/// whose words the stages hear, as the lease of the whole pass's pick for
/// the same request does.
#[test]
fn a_ring_request_with_no_key_takes_its_lease_as_the_whole_pass_issues_it() {
    let (stages, _) = hearing_stages();
    let mut document = ring();
    let heard = PolicySpec::preset("random").expect("a built-in preset");
    let mut heard = heard.profiles.into_values().next().expect("its profile");
    heard.pick = "hears".into();
    document.profiles.insert("heard".into(), heard);
    let mut binding = document.bindings[0].clone();
    binding.matcher.model = "heard-*".to_owned();
    binding.profile = Some("heard".into());
    document.bindings.insert(0, binding);
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let engine = InProcess::new(spec.expect("the stages hold the picker"));

    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let says = Says::neither(request(), &members);
    let short = decided_for(&engine, &says);
    assert_eq!(says.asks.made.get(), 0, "noted, none made");
    let asks = Asks::of(request(), Some(&members));
    let whole = decided(&engine, &asks);
    for (road, decided) in [("the short road", &short), ("the whole pass", &whole)] {
        let pick = decided.decision.pick().expect("a pick");
        let placed = (pick.session_verdict, pick.placed_by());
        assert_eq!(placed, (SessionVerdict::None, PlacedBy::Stages), "{road}");
        let hear = lease_events::stages_hear(&decided.decision, Side::Single);
        assert!(hear, "{road}: the stages hear its words");
        let lease = decided.lease.as_ref().expect("a lease").lease;
        assert_eq!(lease.session, Session::NONE, "{road}");
        assert_eq!(lease.session_verdict, SessionVerdict::None, "{road}");
        assert_eq!(lease.kind, LeaseKind::Credit, "{road}");
    }
    let short_pick = short.decision.pick().expect("a pick");
    assert_eq!(short_pick.targets.len(), 1, "one target");
    assert_eq!(
        short_pick.trace.survivors.get(),
        None,
        "no survivor counted"
    );
}

/// A request stated ahead says the client's word of itself: its facts
/// state a client's key or none, whatever the document.
#[test]
fn a_request_stated_ahead_says_whether_it_states_a_clients_key() {
    let spec = AppliedSpec::validate(&ring()).expect("the document validates");
    assert!(!request().states_client_key(&spec));
    let mut keyed = request();
    keyed.facts.client_key = 9;
    assert!(keyed.states_client_key(&spec));
    assert!(!keyed.states_session_key(&spec), "no session's key");
}
