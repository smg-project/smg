use super::*;

#[test]
fn a_keys_count_is_read_under_the_name_its_requests_maker_states() {
    struct ByNumber<'a>(Asks<'a>);

    impl RequestMaker for ByNumber<'_> {
        fn model(&self) -> &str {
            self.0.model()
        }

        fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
            self.0.make(spec)
        }

        fn session_counted_under(&self) -> SessionCountedUnder {
            SessionCountedUnder::SessionNumber
        }
    }

    impl LendsLists for ByNumber<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            self.0.workers()
        }
    }

    fn next(
        engine: &InProcess,
        list: &[Arc<dyn Worker>],
        maker: &impl LendsLists,
        name: &str,
    ) -> (SessionVerdict, bool) {
        let now = Instant::now();
        let mut guard =
            DecisionGuard::decide_under(engine, GatewayId::LOCAL, maker, now).expect("a decision");
        let owner = guard.take(0).expect("the first target");
        guard.dispatched(now);
        for _ in 0..2 {
            list[owner.position as usize].increment_load();
            list[owner.position as usize].increment_routing_key_load(name);
        }
        let decided = engine.decide_under(GatewayId::LOCAL, maker, now);
        let (decided, _) = decided.expect("an answer").whole().expect("a whole one");
        let pick = *decided.decision.pick().expect("a pick");
        let went = pick.targets.first().expect("a target");
        (pick.session_verdict, went.id != owner.id)
    }

    let keyed = || {
        let mut keyed = request();
        keyed.facts.session_key = Identity::plain("talk-1");
        keyed
    };
    let mut digits = [0; Session::TEXT_LEN];
    let number = keyed().facts.session().text(&mut digits).to_owned();
    let decided = |by_number: bool, name: &str| {
        let mut document = PolicySpec::preset("manual").expect("a built-in preset");
        let rule = document.rule_mut(0);
        let rule = rule.expect("the stock rule");
        (rule.inflight_cap, rule.assignment) = (2, Assignment::MinLoad);
        document.generation = 1;
        let spec = AppliedSpec::validate(&document).expect("the document validates");
        let (engine, list) = (InProcess::new(spec), pool(4));
        let members = PublishedList::new(Arc::clone(&list));
        let asks = Asks::of(keyed(), Some(&members));
        if by_number {
            next(&engine, &list, &ByNumber(asks), name)
        } else {
            next(&engine, &list, &asks, name)
        }
    };
    let (handed_on, kept) = (
        (SessionVerdict::Respill, true),
        (SessionVerdict::Pinned, false),
    );
    assert_eq!(decided(false, "talk-1"), handed_on, "a guard's count");
    assert_eq!(decided(false, &number), kept, "no count of a guard's");
    assert_eq!(
        decided(true, &number),
        handed_on,
        "the held decisions' count"
    );
    assert_eq!(decided(true, "talk-1"), kept, "no count of a held decision");
}

struct Sends<'a> {
    asks: Asks<'a>,
    to: bool,
    page: Cell<usize>,
}

impl RequestMaker for Sends<'_> {
    fn model(&self) -> &str {
        self.asks.model()
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        self.asks.make(spec)
    }

    fn plain(&self) -> Option<Plain> {
        self.asks.plain()
    }

    fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
        self.asks.loads()
    }

    fn token_key(&self, page: usize) -> Option<TokenKey<'_>> {
        self.page.set(page);
        self.asks.token_key(page)
    }

    fn text_key(&self) -> Option<TextKey<'_>> {
        self.asks.text_key()
    }

    fn sends_to(&self, _: &Target) -> bool {
        self.to
    }
}

impl LendsLists for Sends<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.asks.workers()
    }
}

/// On a followed pin, `Untold` skips lookup. `Told` uses the lent tree's page without a full pass.
#[test]
fn a_followed_pin_is_stored_in_a_lent_tree_by_the_rules_word() {
    for kept in [RulePlaced::Untold, RulePlaced::Told] {
        let (engine, tree) = lending(default_under_sessions(kept));
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let prompt = |first: u32| (first..first + 1_024).collect::<Vec<u32>>();
        let sent = |tokens: &[u32], key: u64, seed: u64, to: bool| {
            let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
            let mut asked = request();
            asked.facts.seed = seed;
            asked.facts.session_key = Identity::hashed(key);
            hashes.write_to(&mut asked.facts);
            let asks = Asks {
                key: Some(tokens),
                ..Asks::of(asked, Some(&members))
            };
            let host = Sends {
                asks,
                to,
                page: Cell::new(0),
            };
            let now = Instant::now();
            let mut guard = DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &host, now)
                .expect("a decision");
            let pick = *guard.decision().pick().expect("a pick");
            let target = guard.take(0).expect("the first target");
            guard.dispatched(now);
            guard.completed(
                &Outcome {
                    side: Side::Single,
                    served: target.id,
                    status: 200,
                    class: TransportClass::Ok,
                    ttft_micros: 0,
                    tokens_in: 0,
                    tokens_out: 0,
                    duration_micros: 0,
                    tokens_cached: 0,
                },
                now,
            );
            (
                target.position,
                pick,
                (host.asks.keyed.get(), host.page.get()),
            )
        };
        let stored = |tokens: &[u32]| {
            let found = tree.match_prefix_with_counts(tokens);
            (found.matched_token_count, found.matched_tenants)
        };
        let own = kept == RulePlaced::Told;
        for key in 1..=6_u32 {
            let seed = u64::from(key);
            let (pin, _, entry) = sent(&prompt(key * 100_000), seed, seed, true);
            assert_eq!(entry, (1, 16), "{kept:?}: key {key}: a new key's entry");
            let at = vec![TenantId::from(list[pin as usize].url())];
            let fresh = prompt(key * 100_000 + 50_000);
            let (went, pick, entry) = sent(&fresh, seed, 1, true);
            assert_eq!(
                (went, pick.placed_by()),
                (pin, PlacedBy::Rule),
                "{kept:?}: key {key}"
            );
            let whole = !pick.trace.drew_first();
            assert!(!whole, "{kept:?}: key {key}: the whole decision ran");
            if own {
                assert_eq!(
                    entry,
                    (1, 16),
                    "key {key}: the pin's entry, by the tree's page"
                );
                assert_eq!(stored(&fresh), (1_024, at), "key {key}: the pin's prompt");
            } else {
                assert_eq!(entry, (0, 0), "key {key}: a kept pin's entry");
                assert_eq!(stored(&fresh), (0, Vec::new()), "key {key}: a kept prompt");
            }
            // The helper still dispatches to isolate the effect of `sends_to` on storage.
            let refused = prompt(key * 100_000 + 70_000);
            let (went, _, entry) = sent(&refused, seed, 2, false);
            assert_eq!(went, pin, "{kept:?}: key {key}");
            assert_eq!(entry.0, u32::from(own), "{kept:?}: key {key}: the entry");
            assert_eq!(stored(&refused), (0, Vec::new()), "{kept:?}: key {key}");
        }
    }
}

#[test]
fn a_request_with_no_key_is_never_its_sessions_rules() {
    for ruled in [true, false] {
        let engine = {
            let mut document = PolicySpec::preset("manual").expect("a built-in preset");
            if !ruled {
                document.set_rule(0, None);
            }
            document.generation = 1;
            let applied = AppliedSpec::validate(&document).expect("the document validates");
            InProcess::new(applied)
        };
        let list = pool(8);
        let members = PublishedList::new(Arc::clone(&list));
        let placed_by = |key: u64| {
            let mut asked = request();
            asked.facts.seed = 7;
            asked.facts.session_key = Identity::hashed(key);
            let asks = Asks::of(asked, Some(&members));
            let now = Instant::now();
            let mut guard = DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now)
                .expect("a decision");
            let leased = ruled && key != 0;
            assert_eq!(guard.lease().is_some(), leased, "key {key}");
            assert_eq!(guard.take(0).is_some(), leased, "key {key}");
            guard.decision().pick().expect("a pick").placed_by()
        };
        assert_eq!(placed_by(0), PlacedBy::Stages, "no key, ruled: {ruled}");
        let keyed = if ruled {
            PlacedBy::Rule
        } else {
            PlacedBy::Stages
        };
        assert_eq!(placed_by(9), keyed, "a key, ruled: {ruled}");
    }
}

/// Only the session table needs leases here. Keep the last guard alive so the table stays full.
#[test]
fn a_key_a_full_table_gave_no_room_is_issued_no_lease() {
    let engine = {
        let mut document = PolicySpec::preset("manual").expect("a built-in preset");
        document.generation = 1;
        let applied = AppliedSpec::validate(&document).expect("the document validates");
        InProcess::new(applied)
    };
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let asks_of = |key: u64| {
        let mut asked = request();
        asked.facts.session_key = Identity::hashed(key);
        Asks::of(asked, Some(&members))
    };
    let (last, next) = (asks_of(8), asks_of(9));
    let now = Instant::now();
    engine.standing_spec().engine().sessions().one_room_left();
    let held =
        DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &last, now).expect("a decision");
    let said = held.decision().pick().expect("a pick").session_verdict;
    assert!(matches!(said, SessionVerdict::Claimed(_)), "{said:?}");
    assert!(held.lease().is_some(), "the key that took the last room");
    let mut full =
        DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &next, now).expect("a decision");
    let placed = full.decision().pick().expect("the key is placed");
    let (said, named) = (placed.session_verdict, placed.targets.first().is_some());
    assert_eq!(
        (said, named, full.lease().is_some()),
        (SessionVerdict::None, true, false)
    );
    assert!(
        full.take(0).is_none(),
        "a guard with no lease hands no target"
    );
}

#[test]
fn a_followed_pin_of_text_is_stored_in_a_lent_string_tree() {
    let (engine, tree) = lending_text(default_under_sessions(RulePlaced::Told));
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let prompt = |first: u32| format!("{first:08}").repeat(512);
    let sent = |text: &str, key: u64, seed: u64| {
        let hashes = engine.prompt_hashes(MODEL, None, Some(text), HashSeeds::PLAIN);
        let mut asked = request();
        asked.facts.seed = seed;
        asked.facts.session_key = Identity::hashed(key);
        hashes.write_to(&mut asked.facts);
        let asks = Asks {
            text: Some(text),
            ..Asks::of(asked, Some(&members))
        };
        let now = Instant::now();
        let mut guard =
            DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now).expect("a decision");
        let pick = *guard.decision().pick().expect("a pick");
        let target = guard.take(0).expect("the first target");
        guard.dispatched(now);
        guard.completed(
            &Outcome {
                side: Side::Single,
                served: target.id,
                status: 200,
                class: TransportClass::Ok,
                ttft_micros: 0,
                tokens_in: 0,
                tokens_out: 0,
                duration_micros: 0,
                tokens_cached: 0,
            },
            now,
        );
        (target.position, pick, asks.worded.get())
    };
    for key in 1..=6_u32 {
        let seed = u64::from(key);
        let (pin, _, entry) = sent(&prompt(key * 100_000), seed, seed);
        assert_eq!(entry, 1, "key {key}: a new key's entry");
        let fresh = prompt(key * 100_000 + 50_000);
        let (went, pick, entry) = sent(&fresh, seed, 1);
        assert_eq!((went, pick.placed_by()), (pin, PlacedBy::Rule), "key {key}");
        assert_eq!(entry, 1, "key {key}: the pin's entry");
        let found = tree.match_prefix_with_counts(&fresh);
        let at = vec![TenantId::from(list[pin as usize].url())];
        let stored = (found.matched_char_count, found.matched_tenants);
        assert_eq!(stored, (fresh.len(), at), "key {key}: the pin's prompt");
    }
}

#[test]
fn a_pinned_key_held_to_places_is_decided_among_them() {
    let (engine, tree) = lending(default_under_sessions(RulePlaced::Told));
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let prompt = |first: u32| (first..first + 1_024).collect::<Vec<u32>>();
    let sent = |tokens: &[u32], key: u64, places: Option<&[u32]>| {
        let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
        let mut asked = request();
        asked.facts.seed = key;
        asked.facts.session_key = Identity::hashed(key);
        asked.constraints.places = places;
        hashes.write_to(&mut asked.facts);
        let asks = Asks {
            key: Some(tokens),
            ..Asks::of(asked, Some(&members))
        };
        let now = Instant::now();
        let mut guard =
            DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now).expect("a decision");
        let target = guard.take(0).expect("the first target");
        guard.dispatched(now);
        guard.completed(
            &Outcome {
                side: Side::Single,
                served: target.id,
                status: 200,
                class: TransportClass::Ok,
                ttft_micros: 0,
                tokens_in: 0,
                tokens_out: 0,
                duration_micros: 0,
                tokens_cached: 0,
            },
            now,
        );
        target.position
    };
    for key in 1..=6_u32 {
        let pin = sent(&prompt(key * 100_000), u64::from(key), None);
        let places: Vec<u32> = (0..8).filter(|&at| at != pin).take(2).collect();
        let fresh = prompt(key * 100_000 + 50_000);
        let went = sent(&fresh, u64::from(key), Some(&places));
        assert!(places.contains(&went), "key {key}: {went} of {places:?}");
        let found = tree.match_prefix_with_counts(&fresh);
        let at = vec![TenantId::from(list[went as usize].url())];
        let stored = (found.matched_token_count, found.matched_tenants);
        assert_eq!(stored, (1_024, at), "key {key}: the prompt's worker");
    }
}

#[test]
fn a_decision_that_is_lent_no_tree_asks_for_no_entry() {
    let tokens: Vec<u32> = (0..256).collect();
    let asked_of = |name: &str, lends: bool| {
        let engine = if lends {
            lent(name, Also::Nothing).0
        } else {
            preset(name)
        };
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let asks = Asks {
            key: Some(&tokens),
            ..Asks::of(request(), Some(&members))
        };
        let alone = matches!(answered(&engine, &asks), Decided::Alone(_));
        (alone, asks.keyed.get())
    };
    assert_eq!(asked_of("round_robin", true), (true, 0));
    assert_eq!(asked_of("least_load", true), (false, 0));
    assert_eq!(asked_of("cache_aware", true), (false, 1));
    assert_eq!(asked_of("cache_aware", false), (false, 0));
}

#[test]
fn a_worker_said_gone_and_back_at_its_address_serves_its_sessions_again() {
    let (engine, both) = (preset("manual"), pool(2));
    let start = Instant::now();
    let absence = Duration::from_micros(engine.spec().engine().pins_absence_micros());
    let sent = |list: &Arc<[Arc<dyn Worker>]>, turn: u32| {
        let members = PublishedList::new(Arc::clone(list));
        let mut keyed = request();
        keyed.facts.session_key = Identity::hashed(1);
        let asks = Asks::of(keyed, Some(&members));
        served(&engine, &asks, start + absence / 4 * turn).id
    };
    let first = sent(&both, 0);
    let at = usize::from(worker_id(both[1].as_ref()) == first);
    let (gone, other) = (&both[at], Arc::from([Arc::clone(&both[1 - at])]));
    engine.forget(gone.url());
    for turn in 1..=8 {
        assert_ne!(sent(&other, turn), first);
    }
    assert_eq!(sent(&both, 9), first, "it has its key again");
}

#[test]
fn forget_prefixes_clears_prefix_records_without_dropping_session_pins() {
    let spec = AppliedSpec::validate(&handed_whole_of(under_sessions(RulePlaced::Told)))
        .expect("the document validates");
    let (engine, list) = (InProcess::new(spec), pool(2));
    let members = PublishedList::new(Arc::clone(&list));
    let prompt_a: Vec<u32> = (0..64).collect();
    let prompt_b: Vec<u32> = (10_000..10_064).collect();
    let decide_with = |tokens: &[u32], session: Option<u64>| {
        let hashes = engine.prompt_hashes(MODEL, Some(tokens), None, HashSeeds::PLAIN);
        let mut asked = request();
        if let Some(key) = session {
            asked.facts.session_key = Identity::hashed(key);
        }
        hashes.write_to(&mut asked.facts);
        let asks = Asks::of(asked, Some(&members));
        let now = Instant::now();
        let mut guard =
            DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &asks, now).expect("a decision");
        let pick = *guard.decision().pick().expect("a pick");
        let target = guard.take(0).expect("a target");
        guard.dispatched(now);
        guard.completed(
            &Outcome {
                side: Side::Single,
                served: target.id,
                status: 200,
                class: TransportClass::Ok,
                ttft_micros: 0,
                tokens_in: 0,
                tokens_out: 0,
                duration_micros: 0,
                tokens_cached: 0,
            },
            now,
        );
        (target.position as usize, target.id, pick.session_verdict)
    };

    list[1].increment_load();
    list[1].increment_load();
    let (first, first_id, _) = decide_with(&prompt_a, Some(42));
    assert_eq!(first, 0);
    list[1].decrement_load();
    list[1].decrement_load();

    list[0].increment_load();
    list[0].increment_load();
    let (second, second_id, _) = decide_with(&prompt_b, None);
    assert_eq!(second, 1);

    let held_ids = || {
        let mut ids: Vec<WorkerId> = engine
            .affinity()
            .held()
            .into_iter()
            .flat_map(|(_, workers)| workers)
            .collect();
        ids.sort_by_key(|id| id.0);
        ids
    };
    let mut both_ids = vec![first_id, second_id];
    both_ids.sort_by_key(|id| id.0);
    assert_eq!(held_ids(), both_ids);

    engine.forget_prefixes::<&str>(&[]);
    assert_eq!(held_ids(), both_ids);

    engine.forget_prefixes(&[list[0].url()]);
    assert_eq!(held_ids(), vec![second_id]);

    let (pinned_pos, pinned_id, verdict) = decide_with(&prompt_b, Some(42));
    assert_eq!(
        (pinned_pos, pinned_id, verdict),
        (0, first_id, SessionVerdict::Pinned)
    );
}
