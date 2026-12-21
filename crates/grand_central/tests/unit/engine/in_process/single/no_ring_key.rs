use super::*;
use crate::document::spec::{BoundedLoadParams, ConsistentHashParams};

struct Says<'a> {
    asks: Asks<'a>,
    session: bool,
    client: Option<bool>,
    asked: Cell<(u32, u32)>,
}

impl<'a> Says<'a> {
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

fn answered_to(engine: &InProcess, says: &Says<'_>) -> Decided {
    let decided = engine.decide_under(GatewayId::LOCAL, says, Instant::now());
    decided.expect("an answer")
}

fn decided_for(engine: &InProcess, says: &Says<'_>) -> DecideOutcome {
    match answered_to(engine, says) {
        Decided::Whole(decided, _) => decided,
        Decided::Alone(pick) => panic!("a whole decision, not {pick:?}"),
    }
}

fn first_place(decided: &DecideOutcome) -> usize {
    let pick = decided.decision.pick().expect("a pick");
    pick.targets.first().expect("a target").position as usize
}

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

#[test]
fn no_other_place_of_a_ring_asks_the_maker() {
    let profile = |document: &mut PolicySpec| {
        let profile = document.profiles.get_mut("consistent_hashing");
        profile.expect("the preset's profile").clone()
    };
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    let rule = manual.rule(0).cloned().expect("its rule");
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

#[test]
fn a_request_stated_ahead_says_whether_it_states_a_clients_key() {
    let spec = AppliedSpec::validate(&ring()).expect("the document validates");
    assert!(!request().states_client_key(&spec));
    let mut keyed = request();
    keyed.facts.client_key = 9;
    assert!(keyed.states_client_key(&spec));
    assert!(!keyed.states_session_key(&spec), "no session's key");
}

#[test]
fn keyless_ring_request_excludes_retired_worker_on_both_alone_paths() {
    let engine = preset("consistent_hashing");
    let one = pool(1);
    let members = PublishedList::new(Arc::clone(&one));
    engine.forget(one[0].url());
    let says = Says::neither(request(), &members);
    let decided = decided_for(&engine, &says);
    assert!(
        decided.decision.pick().is_none(),
        "alone_by must shed a retired lone worker, got {:?}",
        decided.decision
    );

    let two = pool(2);
    let members_two = PublishedList::new(Arc::clone(&two));
    let engine_two = preset("consistent_hashing");
    engine_two.forget(two[0].url());
    let live_id = worker_id(two[1].as_ref());
    let says_two = Says::neither(request(), &members_two);
    for round in 0..32 {
        match answered_to(&engine_two, &says_two) {
            Decided::Alone(pick) => {
                assert_eq!(
                    pick.place, 1,
                    "round {round}: alone_by picked retired worker"
                );
            }
            Decided::Whole(decided, _) => {
                let ids: Vec<WorkerId> = decided
                    .decision
                    .pick()
                    .expect("live worker survives")
                    .targets
                    .iter()
                    .map(|t| t.id)
                    .collect();
                assert_eq!(ids, [live_id], "round {round}");
            }
        }
    }

    let by_req_spec = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-tier"]},
        "profiles":{
          "ring":{"filter":["healthy","not-overloaded","not-tried"],"score":["consistent-hash"],"pick":"best"}},
        "bindings":[
          {"match":{"model":"*","header":{"name":"x-tier","values":["gold"]}},"profile":"ring"},
          {"match":{"model":"*"},"profile":"ring"}]}"#;
    let by_req_doc: PolicySpec = serde_json::from_str(by_req_spec).expect("valid spec");
    let by_req_engine: &'static InProcess = Box::leak(Box::new(engine_of(&by_req_doc)));
    assert!(by_req_engine.in_force().matches_requests);
    let stale_one = pool(1);
    let stale_members = PublishedList::new(Arc::clone(&stale_one));
    let gold = [("x-tier", "gold")];
    let live_outcome = by_req_engine.place(&crate::engine::PlaceRequest {
        headers: &gold,
        ..crate::engine::PlaceRequest::of(MODEL, WorkerLists::Single(stale_members.lent()))
    });
    assert!(
        live_outcome.is_ok(),
        "live worker placed via alone_by_request"
    );
    by_req_engine.forget(stale_one[0].url());
    let outcome = by_req_engine.place(&crate::engine::PlaceRequest {
        headers: &gold,
        ..crate::engine::PlaceRequest::of(MODEL, WorkerLists::Single(stale_members.lent()))
    });
    assert!(
        outcome.is_err(),
        "alone_by_request must shed a retired lone worker, got {outcome:?}"
    );
}
