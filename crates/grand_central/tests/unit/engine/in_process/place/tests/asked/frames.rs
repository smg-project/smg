use super::*;
use crate::{document::PolicySettings, tracking::KeyRead};

struct Unnamed;

impl PromptEntry for Unnamed {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        None
    }
}

#[tokio::test(start_paused = true)]
async fn the_frame_states_the_request_as_a_controller_reads_it() {
    let mut peer = Peer::new(9);
    peer.read_hello().await;
    let host = Host::of(preset("cache_aware"), 3, &peer);
    let tokens = (0..600).collect::<Vec<u32>>();
    let tried = [worker_id(host.workers[2].as_ref()), WorkerId(5)];
    let retried = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tokens),
            entry: Some(&Unnamed),
            ..Prompt::NONE
        },
        attempt: 1,
        tried: &tried,
        ..host.request()
    };
    let sent = host.frame(&mut peer, &retried);
    let facts = sent.facts.expect("the request's facts");
    assert_eq!((facts.attempt, facts.tried), (1, vec![host.rows[2].0]));
    assert!(!facts.block_hashes.is_empty(), "hashed at the making");
    assert_eq!(sent.named_worker, None);
    let excluded = sent.constraints.map(|stated| stated.excluded);
    assert_eq!(excluded, Some(Vec::new()));

    let unnamed = || PlaceRequest {
        request_id: None,
        ..host.request()
    };
    let explained = PlaceRequest {
        explain_id: Some("the host's name"),
        ..unnamed()
    };
    let sent = host.frame(&mut peer, &explained);
    assert_eq!(sent.request_id, b"the host's name");
    let headers = [("x-request-id", "a header's value")];
    let by_header = PlaceRequest {
        headers: &headers,
        explain_id_header: Some("x-request-id"),
        ..unnamed()
    };
    let sent = host.frame(&mut peer, &by_header);
    assert_eq!(sent.request_id, b"a header's value");

    let (first, second) = (
        host.frame(&mut peer, &unnamed()),
        host.frame(&mut peer, &unnamed()),
    );
    assert_eq!((first.request_id.len(), second.request_id.len()), (8, 8));
    assert_ne!(first.request_id, second.request_id, "a number an ask");

    let long = "r".repeat(300);
    let over = PlaceRequest {
        request_id: Some(&long),
        ..host.request()
    };
    let sent = host.frame(&mut peer, &over);
    assert_eq!(sent.request_id, fingerprint(long.as_bytes()).to_be_bytes());
    let whole = PlaceRequest {
        request_id: Some(&long[..256]),
        ..host.request()
    };
    let sent = host.frame(&mut peer, &whole);
    assert_eq!(sent.request_id, long.as_bytes()[..256]);

    // A wait past the field's range states the longest time the field holds.
    let days = Duration::from_secs(86_400);
    let patient = PlaceRequest {
        request_id: Some("\u{3}"),
        ..host.request()
    };
    let ask = host
        .engine
        .place_asked(&host.link, &host.objects, &patient, days);
    assert!(poll(pin!(ask)).is_pending(), "the ask waits");
    let Poll::Ready(Some(sent)) = poll(pin!(peer.requests.next())) else {
        panic!("an ask went out");
    };
    assert_eq!(sent.facts.map(|facts| facts.budget_micros), Some(u32::MAX));
}

#[tokio::test(start_paused = true)]
async fn the_frame_states_the_number_a_request_names_its_worker_by() {
    let mut peer = Peer::new(3);
    peer.read_hello().await;
    let host = Host::of(preset("consistent_hashing"), 3, &peer);
    assert!(host.engine.spec().names_target());
    let headers = [(target::TARGET, "2")];
    let naming = PlaceRequest {
        headers: &headers,
        ..host.request()
    };
    assert_eq!(host.frame(&mut peer, &naming).named_worker, Some(2));
    let unnamed = PlaceRequest {
        request_id: Some("\u{2}"),
        ..host.request()
    };
    assert_eq!(host.frame(&mut peer, &unnamed).named_worker, None);

    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    target::names_target(&mut document);
    let turns = Host::of(engine_of(&document), 3, &peer);
    assert!(turns.engine.spec().names_target());
    let carried = PlaceRequest {
        request_id: Some("\u{3}"),
        headers: &headers,
        ..turns.request()
    };
    assert_eq!(turns.frame(&mut peer, &carried).named_worker, Some(2));
}

#[tokio::test(start_paused = true)]
async fn the_frame_states_the_places_its_documents_word_reads_on_a_lent_ring() {
    let mut peer = Peer::new(7);
    peer.read_hello().await;
    let keyed = [("x-smg-routing-key", "conv-1")];
    let tokens: Vec<u32> = (0..64).collect();
    let mut asks = 0_u8;
    let mut places = |name: &str, headers: &dyn HeaderRead, lent: bool| {
        let host = Host::of(preset(name), 3, &peer);
        asks += 1;
        let id = char::from(asks).to_string();
        let ring: &dyn LentRing = &ByLength;
        let request = PlaceRequest {
            request_id: Some(&id),
            prompt: Prompt {
                tokens: Some(&tokens),
                ..Prompt::NONE
            },
            headers,
            ring: lent.then_some(ring),
            ..host.request()
        };
        let made = Made::new(host.engine, &request, &[]);
        let own = made.make(host.engine.standing_spec()).facts;
        let own = own.ring_positions.to_vec();
        let sent = host.frame(&mut peer, &request);
        let sent = sent.facts.expect("the request's facts").ring_positions;
        (own, sent)
    };
    let text = "conv-1".len() as u64;
    let ring = "consistent_hashing";
    assert_eq!(places(ring, &keyed, true), (vec![text], vec![text]));
    assert_eq!(places(ring, &keyed, false), (Vec::new(), Vec::new()));
    assert_eq!(places(ring, &(), true), (Vec::new(), Vec::new()));
    let head = vec![2_000 + text];
    assert_eq!(places("prefix_hash", &keyed, true), (head.clone(), head));
    let (heads, sent) = places("prefix_hash", &(), true);
    assert!(!heads.is_empty(), "the host's own request reads its heads");
    assert_eq!(sent, heads, "the heads' places cross as they are stated");
    assert_eq!(places("prefix_hash", &(), false), (Vec::new(), Vec::new()));
    assert_eq!(
        places("round_robin", &keyed, true),
        (Vec::new(), Vec::new())
    );
}

#[tokio::test(start_paused = true)]
async fn the_frame_states_the_size_a_request_states_of_its_body() {
    let tokens = (0..600).collect::<Vec<u32>>();
    let prompt = Prompt {
        tokens: Some(&tokens),
        ..Prompt::NONE
    };
    for protocol in [3, 1] {
        let mut peer = Peer::speaking(2, protocol);
        peer.read_hello().await;
        let host = Host::new(3, &peer);
        let sized = PlaceRequest {
            prompt,
            body_tokens: 4_096,
            ..host.request()
        };
        let sent = host.frame(&mut peer, &sized);
        let count = sent.facts.map(|facts| facts.prompt_tokens);
        assert_eq!((sent.body_tokens, count), (4_096, Some(600)), "{protocol}");
        let bare = PlaceRequest {
            request_id: Some("\u{2}"),
            prompt,
            ..host.request()
        };
        let sent = host.frame(&mut peer, &bare);
        let count = sent.facts.map(|facts| facts.prompt_tokens);
        assert_eq!((sent.body_tokens, count), (0, Some(600)), "{protocol}");
    }
}

#[tokio::test(start_paused = true)]
async fn the_frame_states_no_tenant_for_a_request_that_states_none() {
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let host = Host::new(3, &peer);
    let sent = host.frame(&mut peer, &host.request());
    let tenant = sent.facts.map(|facts| facts.tenant);
    assert_eq!(tenant, Some(None), "no tenant stated");
    let named = PlaceRequest {
        request_id: Some("\u{2}"),
        tenant: Some("acme"),
        ..host.request()
    };
    let sent = host.frame(&mut peer, &named);
    let tenant = sent.facts.and_then(|facts| facts.tenant);
    assert!(tenant.is_some(), "the tenant the request states");
}

#[tokio::test(start_paused = true)]
async fn a_pairs_frame_states_the_one_list_its_two_sides_read() {
    let mut peer = Peer::new(3);
    peer.read_hello().await;
    let keyed = [("x-smg-routing-key", "conv-1")];
    let tokens: Vec<u32> = (0..64).collect();
    let gate = Gate {
        full: usize::MAX,
        no_room: usize::MAX,
        asked: RefCell::default(),
    };
    let mut asks = 0_u8;
    let mut places = |sides: [&str; 2], headers: &dyn HeaderRead| {
        let mut document = PolicySpec::pair_presets(sides[0], sides[1]).expect("presets");
        document.generation = 1;
        let pair = PairHost::of(engine_of(&document), 2, 0, &peer);
        asks += 1;
        let id = char::from(asks).to_string();
        let ring: &dyn LentRing = &ByLength;
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tokens),
                ..Prompt::NONE
            },
            headers,
            ring: Some(ring),
            ..PairHost::request(&id, pair.lists(&gate))
        };
        let made = Made::new(pair.host.engine, &request, &[]);
        let own = made.make(pair.host.engine.standing_spec()).facts;
        let own = (
            own.ring_positions.to_vec(),
            own.decode_ring_positions.is_some(),
        );
        let sent = pair.host.frame(&mut peer, &request);
        let sent = sent.facts.expect("the request's facts").ring_positions;
        (own, sent)
    };
    let text = "conv-1".len() as u64;
    let prefix = ["prefix_hash"; 2];
    let head = vec![2_000 + text];
    assert_eq!(places(prefix, &keyed), ((head.clone(), false), head));
    let ((heads, apart), sent) = places(prefix, &());
    assert!(!heads.is_empty() && !apart, "one list is both sides'");
    assert_eq!(sent, heads, "the heads' places cross as they are stated");
    let ((prefill, apart), sent) = places(["consistent_hashing", "prefix_hash"], &keyed);
    assert_eq!((prefill, apart), (vec![text], true), "a list a side");
    assert!(sent.is_empty(), "two lists cross in no frame");
}

#[tokio::test(start_paused = true)]
async fn the_frame_states_a_place_by_the_rule_of_its_requests_own_binding() {
    let mut peer = Peer::new(8);
    peer.read_hello().await;
    let keyed = [("x-smg-routing-key", "conv-1")];
    let tokens: Vec<u32> = (0..64).collect();
    let text = "conv-1".len() as u64;
    let mut asks = 0_u8;
    for (long, short) in [("ring", "near"), ("near", "ring")] {
        let document = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "view":{{"routing_key":{{"sources":[{{"header":"x-smg-routing-key"}}]}}}},
                "profiles":{{
                  "near":{{"score":[{{"consistent-hash":{{"prefix_tokens":16}}}}],
                          "pick":"best"}},
                  "ring":{{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"}}}},
                "bindings":[
                  {{"match":{{"model":"*","prompt_tokens":{{"min":32}}}},"profile":"{long}"}},
                  {{"match":{{"model":"*"}},"profile":"{short}"}}]}}"#
        );
        let document: PolicySpec = serde_json::from_str(&document).expect("a well-formed document");
        let catalog = StageRegistry::builtin()
            .lending_rings()
            .asking_by_placing_calls();
        let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
        let host = Host::of(
            InProcess::new(spec.expect("the document validates")),
            3,
            &peer,
        );
        let mut places = |ids: &[u32], headers: &dyn HeaderRead| {
            asks += 1;
            let id = char::from(asks).to_string();
            let ring: &dyn LentRing = &ByLength;
            let request = PlaceRequest {
                request_id: Some(&id),
                prompt: Prompt {
                    tokens: Some(ids),
                    ..Prompt::NONE
                },
                headers,
                ring: Some(ring),
                ..host.request()
            };
            let made = Made::new(host.engine, &request, &[]);
            let own = made.make(host.engine.standing_spec()).facts;
            let own = own.ring_positions.to_vec();
            let sent = host.frame(&mut peer, &request);
            let sent = sent.facts.expect("the request's facts").ring_positions;
            (own, sent)
        };
        let (by_key, by_head) = if long == "ring" {
            (&tokens[..], &tokens[..24])
        } else {
            (&tokens[..24], &tokens[..])
        };
        assert_eq!(places(by_key, &keyed), (vec![text], vec![text]), "{long}");
        assert_eq!(places(by_key, &()), (Vec::new(), Vec::new()), "{long}");
        let head = vec![2_000 + text];
        let stated = (head.clone(), head);
        assert_eq!(places(by_head, &keyed), stated, "{long}: the value's head");
        let (heads, sent) = places(by_head, &());
        assert!(!heads.is_empty(), "{long}: its own request reads its heads");
        assert_eq!(sent, heads, "{long}: the heads' places cross as stated");
    }
}

#[tokio::test(start_paused = true)]
async fn each_frame_states_the_heads_its_own_bindings_rule_cuts() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let tokens: Vec<u32> = (0..64).collect();
    let near = r#""near":{"score":[{"consistent-hash":{"prefix_tokens":16}}],"pick":"best"}"#;
    let far = r#""far":{"score":[{"consistent-hash":{"prefix_tokens":32}}],"pick":"best"}"#;
    let engine_under = |profiles: &str, bindings: &str| {
        let document = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{{{profiles}}},"bindings":[{bindings}]}}"#
        );
        let document: PolicySpec = serde_json::from_str(&document).expect("a well-formed document");
        let catalog = StageRegistry::builtin()
            .lending_rings()
            .asking_by_placing_calls();
        let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
        InProcess::new(spec.expect("the document validates"))
    };
    let mut asks = 0_u8;
    let mut places = |host: &Host, ids: &[u32], framed: Option<&mut Peer>| {
        asks += 1;
        let id = char::from(asks).to_string();
        let ring: &dyn LentRing = &ByLength;
        let request = PlaceRequest {
            request_id: Some(&id),
            prompt: Prompt {
                tokens: Some(ids),
                ..Prompt::NONE
            },
            ring: Some(ring),
            ..host.request()
        };
        let made = Made::new(host.engine, &request, &[]);
        let own = made.make(host.engine.standing_spec()).facts;
        let own = own.ring_positions.to_vec();
        let sent = framed.map(|peer| {
            let sent = host.frame(peer, &request);
            sent.facts.expect("the request's facts").ring_positions
        });
        (own, sent)
    };
    let (long, short) = (&tokens[..], &tokens[..40]);
    let all = |name: &str| format!(r#"{{"match":{{"model":"*"}},"profile":"{name}"}}"#);
    let alone = Host::of(engine_under(near, &all("near")), 3, &peer);
    let (by_near, _) = places(&alone, long, None);
    assert_eq!(
        places(&alone, short, None).0,
        by_near,
        "one head of sixteen"
    );
    let alone = Host::of(engine_under(far, &all("far")), 3, &peer);
    let (by_far, _) = places(&alone, long, None);
    assert_eq!(
        places(&alone, short, None).0,
        by_far,
        "one head of thirty-two"
    );
    assert!(
        !by_near.is_empty() && !by_far.is_empty(),
        "each rule cuts a head"
    );
    assert_ne!(by_near, by_far, "two rules cut two lists");
    for (first, second) in [("far", "near"), ("near", "far")] {
        let bindings = format!(
            r#"{{"match":{{"model":"*","prompt_tokens":{{"min":48}}}},"profile":"{first}"}},{}"#,
            all(second)
        );
        let both = Host::of(engine_under(&format!("{near},{far}"), &bindings), 3, &peer);
        let (of_long, of_short) = if first == "far" {
            (&by_far, &by_near)
        } else {
            (&by_near, &by_far)
        };
        let stated = (of_long.clone(), Some(of_long.clone()));
        assert_eq!(
            places(&both, long, Some(&mut peer)),
            stated,
            "{first}: long"
        );
        let stated = (of_short.clone(), Some(of_short.clone()));
        assert_eq!(
            places(&both, short, Some(&mut peer)),
            stated,
            "{first}: short"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn nothing_of_a_request_that_is_not_asked_is_made() {
    fn asked_with<'a>(host: &'a Host, headers: &'a dyn HeaderRead) -> PlaceRequest<'a> {
        PlaceRequest {
            headers,
            ..host.request()
        }
    }
    let carried = [(target::TARGET, "1")];
    let mut old = Peer::speaking(1, 1);
    old.read_hello().await;
    let host = Host::of(preset("consistent_hashing"), 3, &old);
    let demanding = target::Counted::of(&carried);
    let stated = PlaceRequest {
        demands: Demands {
            vision: true,
            ..Demands::default()
        },
        ..asked_with(&host, &demanding)
    };
    drop(host.ask(&stated).await);
    assert_eq!(demanding.every.get(), 0, "a demand no frame would state");
    assert!(poll(pin!(old.requests.next())).is_pending(), "nothing sent");

    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::of(preset("consistent_hashing"), 3, &peer);
    let hurried = target::Counted::of(&carried);
    let (link, request) = (&host.link, asked_with(&host, &hurried));
    for wait in [Duration::ZERO, Duration::from_nanos(999)] {
        let no_wait = host.engine.place_asked(link, &host.objects, &request, wait);
        assert_eq!(no_wait.await.heard(), None, "no frame for {wait:?}");
    }
    assert_eq!(hurried.every.get(), 0, "no time the frame can state");

    let standing = target::Counted::of(&carried);
    let sent = host.frame(&mut peer, &asked_with(&host, &standing));
    assert_eq!(sent.named_worker, Some(1));
    let (named, every) = (standing.reads.get(), standing.every.get());
    assert!(every > named, "the request was made for its frame");

    peer.end_session().await;
    let away = target::Counted::of(&carried);
    let asked = host.ask(&asked_with(&host, &away)).await;
    assert_eq!(away.every.get(), 0, "nothing of the request was made");
    let placement = asked.place(&asked_with(&host, &away)).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
    assert_eq!(placement.profile, "consistent_hashing");
    assert!(away.every.get() > 0, "the host's own call made it");
}

#[tokio::test(start_paused = true)]
async fn prefill_only_single_skips_controller_frame_and_falls_back_to_local_pd_pair_prefill() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let document: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "plans": { "pd-pair": { "pairing": "lenient", "decode": "with-prefill" } },
        "profiles": {
            "pf": { "filter": ["healthy"], "pick": "round-robin" },
            "dc": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "bindings": [
            { "match": { "model": "*" }, "plan": "pd-pair", "profile": { "prefill": "pf", "decode": "dc" } }
        ]
    }))
    .expect("pd-pair policy spec");
    let spec = AppliedSpec::validate_in(&document, &StageRegistry::builtin(), &[])
        .expect("pd-pair spec validates");
    let host = Host::of(InProcess::new(spec), 2, &peer);
    let request = PlaceRequest {
        prefill_only: true,
        ..host.request()
    };
    let asked = host.ask(&request).await;
    assert_eq!(
        asked.heard(),
        None,
        "prefill-only single request must not send a controller frame"
    );
    assert!(
        poll(pin!(peer.requests.next())).is_pending(),
        "no wire request sent to controller"
    );
    let placement = asked
        .place(&request)
        .expect("local fallback places against pd-pair prefill profile");
    assert_eq!(placement.profile, "pf");
    assert!(placement.decode.is_none());
}

#[tokio::test(start_paused = true)]
async fn a_pair_and_its_decode_count_one_round_trip_per_queued_frame() {
    #[derive(Clone, Copy, Debug)]
    enum End {
        ClosedBeforeSend,
        ClosedAfterSend,
        Unreadable,
        Timeout,
        Busy,
        Pick,
    }

    async fn finish<T>(peer: &mut Peer, ask: impl Future<Output = T>, end: End, pick: Answer) -> T {
        let mut ask = pin!(ask);
        if !matches!(end, End::ClosedBeforeSend) {
            assert!(poll(ask.as_mut()).is_pending());
            peer.requests.next().await.expect("the frame left");
        }
        let term = peer.link.term_floor();
        match end {
            End::ClosedBeforeSend | End::ClosedAfterSend => peer.end_session().await,
            End::Unreadable => peer.answer(1, term, Answer::Decision(proto::Decision::default())),
            End::Timeout => {}
            End::Busy => peer.answer(1, term, Answer::Busy(proto::Busy::default())),
            End::Pick => peer.answer(1, term, pick),
        }
        ask.await
    }

    for (end, expected) in [
        (End::ClosedBeforeSend, None),
        (End::ClosedAfterSend, Some(false)),
        (End::Unreadable, Some(false)),
        (End::Timeout, Some(false)),
        (End::Busy, Some(true)),
        (End::Pick, Some(true)),
    ] {
        let mut peer = Peer::speaking(2, 2);
        peer.read_hello().await;
        let pair = PairHost::of(later(), 2, 0, &peer);
        let ask = pair.host.ask(&again(&pair));
        let pick = pairs_under(&[pair.rows(0)], &[proto::Side::Prefill]);
        let asked = finish(&mut peer, ask, end, pick).await;
        assert_eq!(asked.heard(), expected, "pair {end:?}");

        let mut peer = Peer::speaking(2, 2);
        peer.read_hello().await;
        let pair = PairHost::of(later(), 2, 0, &peer);
        let request = again(&pair);
        let mut placement = chosen(&pair, &mut peer, &request).await;
        let ask = placement.decode_asked(&pair.host.objects, &request, WAIT);
        let pick = pairs_under(&[pair.rows(0)], &[proto::Side::Decode]);
        let asked = finish(&mut peer, ask, end, pick).await;
        assert_eq!(asked.heard(), expected, "decode {end:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_lost_decode_counts_only_if_its_frame_left() {
    for sent in [false, true] {
        let mut peer = Peer::speaking(2, 2);
        peer.read_hello().await;
        let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
        let (host, request) = (&pair.host, again(&pair));
        let mut placement = chosen(&pair, &mut peer, &request).await;
        let mut ask = pin!(placement.decode_asked(&host.objects, &request, WAIT));
        if sent {
            assert!(poll(ask.as_mut()).is_pending());
            peer.requests.next().await.expect("the decode frame left");
        }
        peer.end_session().await;
        let asked = ask.await;
        assert_eq!(asked.heard(), sent.then_some(false), "sent: {sent}");
        let untaken = Err(Unplaced::NoWorkers);
        assert_eq!(placement.decode_placed(asked, &request), untaken);
        assert!(!placement.decode_chosen(), "the side is given up");
    }
}

#[tokio::test(start_paused = true)]
async fn a_controllers_placement_names_its_requests_routing_value() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::of(keyed(), 2, &peer);
    let told = pick_of(&[host.rows[1]]);
    let (facts, asked) = host.asked(&mut peer, &host.request(), told).await;
    assert!(facts.session_key.is_some() && facts.session_key_from_rid);
    let placement = asked.place(&host.request()).expect("a placement");
    assert_eq!(
        (placement.profile, placement.routing_key),
        ("controller", Some(ID))
    );
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
}

#[tokio::test(start_paused = true)]
async fn a_controllers_placement_states_no_source_of_its_requests_key() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let overriding = key_read::overriding(PolicySettings::RoundRobin, Assignment::MinLoad);
    let host = Host::of(overriding, 2, &peer);
    let told = pick_of(&[host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    let placement = asked.place(&host.request()).expect("a placement");
    assert_eq!(
        (
            placement.profile,
            placement.routing_key,
            placement.key_read()
        ),
        ("controller", Some(ID), key_read::NO_KEY)
    );
    let own = host.engine.place(&host.request()).expect("a placement");
    assert_eq!(own.key_read(), [KeyRead::REQUEST_ID, KeyRead::NONE]);
}

#[tokio::test(start_paused = true)]
async fn the_frame_states_the_key_of_the_binding_that_takes_its_request() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-talk"],"routing_key":{"sources":[{"header":"x-talk"}]}},
        "profiles":{"turns":{"filter":["healthy"],"pick":"round-robin"}},
        "sessions":{"talk":{"issue_session_id":true}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"turns",
           "sessions":"talk"},
          {"match":{"model":"*"},"profile":"turns"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let catalog = StageRegistry::builtin()
        .keying_by_binding()
        .issuing_session_ids();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let mut peer = Peer::new(6);
    peer.read_hello().await;
    let host = Host::of(
        InProcess::new(spec.expect("the document validates")),
        3,
        &peer,
    );

    let ids = [7; 300];
    let mut asked = 0_u8;
    let mut key_of = |tokens: usize, headers: &dyn HeaderRead| {
        asked += 1;
        let id = char::from(asked).to_string();
        let own = [("x-request-id", id.as_str())];
        let issued = IssuedSession::over(&own, "x-request-id");
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            },
            headers,
            request_id: Some(id.as_str()),
            issued_session: Some(&issued),
            ..host.request()
        };
        let facts = host.frame(&mut peer, &request).facts;
        let key = facts.expect("the request's facts").session_key;
        key.and_then(|key| key.form)
    };

    let stated = [("x-talk", "t-1")];
    let (long, short) = (key_of(300, &stated), key_of(4, &stated));
    assert_eq!(long, short, "both bindings read view.routing_key");
    assert!(long.is_some());
    assert!(key_of(300, &()).is_some(), "long binding issues an id");
    assert_eq!(key_of(4, &()), None, "short binding issues no id");
}

fn keyed_by_size(mut document: PolicySpec) -> InProcess {
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document.view.headers = vec!["x-talk".to_owned()];
    document.view.routing_key =
        Some(serde_json::from_str(r#"{"sources":[{"header":"x-talk"}]}"#).expect("a routing key"));
    let mut long = document.bindings[0].clone();
    long.matcher.prompt_tokens = serde_json::from_str(r#"{"min":8}"#).ok();
    document.bindings.insert(0, long);
    let rule = serde_json::from_str(r#"{"issue_session_id":true}"#).expect("a sessions rule");
    document.set_rule(0, Some(rule));
    let catalog = StageRegistry::builtin()
        .asking_by_placing_calls()
        .issuing_session_ids();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    InProcess::new(spec.expect("the document validates"))
}

fn key_of(sent: proto::DecideRequest) -> Option<impl PartialEq + fmt::Debug> {
    let key = sent.facts.expect("the request's facts").session_key;
    key.and_then(|key| key.form)
}

fn each_frame_states_its_own_bindings_key<K: PartialEq + fmt::Debug>(keys: &[[Option<K>; 2]]) {
    let [long, short, cut] = keys else {
        panic!("three requests");
    };
    assert!(long[0].is_some() && short[0].is_none());
    assert_eq!(
        long[1], long[0],
        "the decode-again frame states the first frame's key"
    );
    assert!(short[1].is_none());
    assert!(cut[0].is_some() && cut[1].is_none());
}

#[tokio::test(start_paused = true)]
async fn a_pairs_two_frames_state_the_key_of_the_binding_that_takes_each_request() {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin");
    let engine = keyed_by_size(presets.expect("presets"));
    let mut peer = Peer::speaking(6, 2);
    peer.read_hello().await;
    let pair = PairHost::of(engine, 2, 0, &peer).paired_with_all();
    let host = &pair.host;

    let ids = [7; 8];
    let mut keys = Vec::new();
    for (id, first, again) in [("\u{1}", 8, 8), ("\u{2}", 7, 7), ("\u{3}", 8, 7)] {
        let own = [("x-request-id", id)];
        let issued = IssuedSession::over(&own, "x-request-id");
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..first]),
                ..Prompt::NONE
            },
            headers: &own,
            issued_session: Some(&issued),
            decode_again: true,
            ..PairHost::request(id, pair.lists(&Open))
        };
        let told = pairs_under(&[pair.rows(0)], &[proto::Side::Prefill]);
        let (sent, asked) = host.asked_beside(&mut peer, &request, told, None).await;
        let mut placement = asked.place(&request).expect("a placement");
        assert_eq!(placement.routing_key.is_some(), first == 8, "ask {id:?}");
        placement.sent(Side::Prefill);
        let Frame::Dispatched(_) = report(&mut peer).await else {
            panic!("the prefill's dispatch");
        };
        let again_issued = IssuedSession::over(&own, "x-request-id");
        let called = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..again]),
                ..Prompt::NONE
            },
            headers: &own,
            issued_session: Some(&again_issued),
            decode_again: true,
            ..PairHost::request(id, pair.lists(&Open))
        };
        let ask = placement.decode_asked(&host.objects, &called, WAIT);
        let told = pairs_under(&[(pair.rows(0).0, pair.rows(1).1)], &[proto::Side::Decode]);
        let (later, asked) = host.answered(&mut peer, ask, told, None).await;
        assert_eq!(later.decode_of, Some(LEASE), "ask {id:?}");
        placement.decode_placed(asked, &called).expect("a decode");
        placement.sent(Side::Decode);
        placement.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
        placement.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
        for _ in 0..3 {
            report(&mut peer).await;
        }
        keys.push([sent, later].map(key_of));
    }
    each_frame_states_its_own_bindings_key(&keys);
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn an_encode_requests_two_frames_state_the_key_of_the_binding_that_takes_each_request() {
    let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let engine = keyed_by_size(presets.expect("presets"));
    let mut peer = Peer::speaking(6, 2);
    peer.read_hello().await;
    let pair = PairHost::of(engine, 2, 2, &peer).paired_with_all();
    let host = &pair.host;

    let ids = [7; 8];
    let three = EncodeLists::of(
        pair.lists(&Open),
        pair.encoders.lent(),
        &[HANDS; 2],
        &[1, 1],
    );
    let item = [Identity::NONE];
    let items = EncodeItems {
        keys: &item,
        ..EncodeItems::default()
    };
    let mut keys = Vec::new();
    for (id, first, again) in [("\u{1}", 8, 8), ("\u{2}", 7, 7), ("\u{3}", 8, 7)] {
        let own = [("x-request-id", id)];
        let issued = IssuedSession::over(&own, "x-request-id");
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..first]),
                ..Prompt::NONE
            },
            headers: &own,
            request_id: Some(id),
            issued_session: Some(&issued),
            decode_again: true,
            encode: Some(items),
            ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
        };
        let told = pairs_under(&[pair.rows(0)], &[proto::Side::Prefill]);
        let beside = Some(placed_on(&[pair.encoder(0).0], false));
        let (sent, asked) = host.asked_beside(&mut peer, &request, told, beside).await;
        let mut placement = asked.place(&request).expect("a placement");
        assert_eq!(placement.routing_key.is_some(), first == 8, "ask {id:?}");
        let Frame::Dispatched(_) = report(&mut peer).await else {
            panic!("the encode side's dispatch");
        };
        placement.sent(Side::Prefill);
        let Frame::Dispatched(_) = report(&mut peer).await else {
            panic!("the prefill's dispatch");
        };
        let again_issued = IssuedSession::over(&own, "x-request-id");
        let called = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..again]),
                ..Prompt::NONE
            },
            headers: &own,
            request_id: Some(id),
            issued_session: Some(&again_issued),
            decode_again: true,
            encode: Some(items),
            ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
        };
        let ask = placement.decode_asked(&host.objects, &called, WAIT);
        let told = pairs_under(&[(pair.rows(0).0, pair.rows(1).1)], &[proto::Side::Decode]);
        let (later, asked) = host.answered(&mut peer, ask, told, None).await;
        assert_eq!(later.decode_of, Some(LEASE), "ask {id:?}");
        placement.decode_placed(asked, &called).expect("a decode");
        placement.sent(Side::Decode);
        placement.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
        placement.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
        for _ in 0..3 {
            report(&mut peer).await;
        }
        keys.push([sent, later].map(key_of));
    }
    each_frame_states_its_own_bindings_key(&keys);
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn an_asked_request_is_issued_one_session_id_at_both_halves() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-talk"],"routing_key":{"sources":[{"header":"x-talk"}]}},
        "profiles":{"turns":{"filter":["healthy"],"pick":"round-robin"}},
        "sessions":{"sticky":{"issue_session_id":true}},
        "bindings":[
          {"match":{"model":"*"},"profile":"turns",
           "sessions":"sticky"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let catalog = StageRegistry::builtin().issuing_session_ids();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let mut peer = Peer::new(3);
    peer.read_hello().await;
    let host = Host::of(
        InProcess::new(spec.expect("the document validates")),
        3,
        &peer,
    );

    let own = [("x-request-id", "request-7")];
    let first = IssuedSession::over(&own, "x-request-id");
    let stated = PlaceRequest {
        headers: &own,
        issued_session: Some(&first),
        ..host.request()
    };
    let told = pick_of(&[host.rows[1]]);
    let (facts, asked) = host.asked(&mut peer, &stated, told).await;
    let key = facts.session_key.and_then(|key| key.form);
    assert!(key.is_some(), "the issued id is the frame's key");
    let id = first.id().expect("an issued id").to_owned();

    let second = IssuedSession::over(&own, "x-request-id");
    let stated = PlaceRequest {
        headers: &own,
        issued_session: Some(&second),
        ..host.request()
    };
    let placement = asked.place(&stated).expect("a placement");
    assert_eq!(
        (placement.profile, placement.routing_key),
        ("controller", Some(id.as_str()))
    );
    assert_eq!(second.id(), Some(id.as_str()));

    let mut asks = 1_u8;
    let mut key_of = |headers: &dyn HeaderRead| {
        asks += 1;
        let own_id = char::from(asks).to_string();
        let request = PlaceRequest {
            headers,
            request_id: Some(own_id.as_str()),
            ..host.request()
        };
        let facts = host.frame(&mut peer, &request).facts;
        let key = facts.expect("the request's facts").session_key;
        key.and_then(|key| key.form)
    };
    let back = [("x-talk", id.as_str())];
    assert_eq!(key_of(&back), key, "the id brought back");
    assert_eq!(key_of(&own), None, "a request lent no value is asked no id");
}

#[tokio::test(start_paused = true)]
async fn prompt_hashes_and_placement_share_explicit_view_block_size_on_a_follower() {
    use crate::engine::{DecisionEngine, HashSeeds};

    const TOLD: u32 = 256;
    const EXPLICIT: u32 = 64;

    let hashing = vec![proto::ModelHashing {
        model: MODEL.to_owned(),
        block_size: TOLD,
        kind: proto::HashKind::Token.into(),
        seed_rule: String::new(),
    }];
    let mut peer = Peer::hashing(4, hashing);
    peer.read_hello().await;

    let mut explicit_doc = PolicySpec::preset("cache_aware").expect("cache_aware preset");
    explicit_doc.generation = 1;
    explicit_doc.view.block_size = Some(EXPLICIT);
    let explicit_spec = AppliedSpec::validate(&explicit_doc).expect("valid spec");
    let host = Host::of(InProcess::new(explicit_spec), 2, &peer);
    host.engine
        .affinity()
        .set_told_block_sizes(host.link.hashing());

    let prompt: Vec<u32> = (1..=2 * TOLD).collect();
    let req = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&prompt),
            ..Prompt::NONE
        },
        ..host.request()
    };
    let facts = host
        .frame(&mut peer, &req)
        .facts
        .expect("asked request facts");
    let helper =
        DecisionEngine::prompt_hashes(host.engine, MODEL, Some(&prompt), None, HashSeeds::PLAIN);
    let mut helper_facts = RequestFacts::default();
    helper.write_to(&mut helper_facts);
    assert_eq!(facts.block_size, EXPLICIT);
    assert_eq!(helper_facts.block_size, EXPLICIT);
    assert_eq!(helper_facts.block_hashes.len(), facts.block_hashes.len());
    assert_eq!(
        host.engine
            .affinity()
            .block_size_under(&host.engine.spec(), MODEL),
        Some(EXPLICIT)
    );

    let mut unset_doc = explicit_doc;
    unset_doc.generation = 2;
    unset_doc.view.block_size = None;
    host.engine
        .apply(AppliedSpec::validate(&unset_doc).expect("valid spec"))
        .expect("apply gen 2");
    let req2 = PlaceRequest {
        request_id: Some("2"),
        prompt: Prompt {
            tokens: Some(&prompt),
            ..Prompt::NONE
        },
        ..host.request()
    };
    let facts2 = host
        .frame(&mut peer, &req2)
        .facts
        .expect("asked request facts");
    let helper2 =
        DecisionEngine::prompt_hashes(host.engine, MODEL, Some(&prompt), None, HashSeeds::PLAIN);
    let mut helper2_facts = RequestFacts::default();
    helper2.write_to(&mut helper2_facts);
    assert_eq!(facts2.block_size, TOLD);
    assert_eq!(helper2_facts.block_size, TOLD);
    assert_eq!(helper2_facts.block_hashes.len(), facts2.block_hashes.len());
}

#[tokio::test(start_paused = true)]
async fn a_link_miss_after_redial_does_not_reuse_stale_told_block_size() {
    use crate::engine::{CacheIndex, CacheIndexes};

    struct FixedSize(u32);
    impl CacheIndexes for FixedSize {
        fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
            None
        }
        fn block_size(&self, _: &str) -> Option<u32> {
            Some(self.0)
        }
    }

    const OLD_TOLD: u32 = 256;
    const LOCAL: u32 = 64;

    let hashing = vec![proto::ModelHashing {
        model: MODEL.to_owned(),
        block_size: OLD_TOLD,
        kind: proto::HashKind::Token.into(),
        seed_rule: String::new(),
    }];
    let mut peer = Peer::hashing(4, hashing);
    peer.read_hello().await;

    let mut doc = PolicySpec::preset("cache_aware").expect("cache_aware preset");
    doc.generation = 1;
    doc.view.block_size = None;
    let engine = InProcess::new(AppliedSpec::validate(&doc).expect("valid spec"));
    engine.affinity().set_indexes(Arc::new(FixedSize(LOCAL)));
    let host = Host::of(engine, 2, &peer);
    host.engine
        .affinity()
        .set_told_block_sizes(host.link.hashing());

    let _old = peer.redial(4);
    peer.read_hello().await;

    let prompt: Vec<u32> = (1..=2 * OLD_TOLD).collect();
    let req = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&prompt),
            ..Prompt::NONE
        },
        ..host.request()
    };
    let facts = host
        .frame(&mut peer, &req)
        .facts
        .expect("asked request facts");
    assert_eq!(facts.block_size, LOCAL);
    assert_eq!(facts.block_hashes.len(), (2 * OLD_TOLD / LOCAL) as usize);

    let mut told_peer = Peer::hashing(
        4,
        vec![proto::ModelHashing {
            model: MODEL.to_owned(),
            block_size: OLD_TOLD,
            kind: proto::HashKind::Token.into(),
            seed_rule: String::new(),
        }],
    );
    told_peer.read_hello().await;
    host.engine
        .affinity()
        .set_told_block_sizes(told_peer.link.hashing());
    let req2 = PlaceRequest {
        request_id: Some("2"),
        prompt: Prompt {
            tokens: Some(&prompt),
            ..Prompt::NONE
        },
        ..host.request()
    };
    let facts2 = host
        .frame(&mut peer, &req2)
        .facts
        .expect("asked request facts");
    assert_eq!(facts2.block_size, LOCAL);
    assert_eq!(facts2.block_hashes.len(), (2 * OLD_TOLD / LOCAL) as usize);
}

#[tokio::test(start_paused = true)]
async fn a_standalone_host_ignores_worker_kv_block_size() {
    use smg_worker::{
        identity::builder::BasicWorkerBuilder,
        model_card::ModelCard,
        worker::{WorkerModels, WorkerSpec},
    };

    use crate::engine::{
        in_process::{membership::tests::Registry, task::tests::spawned},
        DecisionEngine, HashSeeds, WorkerData,
    };

    const SPEC_BLOCK: u32 = 16;
    const WORKER_BLOCK: usize = 256;

    let registry = Arc::new(Registry::new());
    let mut worker_spec = WorkerSpec::new("http://worker-0:8000");
    worker_spec.models = WorkerModels::from(vec![ModelCard::new(MODEL)]);
    worker_spec.kv_block_size = Some(WORKER_BLOCK);
    registry
        .register(Arc::new(
            <BasicWorkerBuilder>::from_spec(worker_spec).build(),
        ))
        .expect("register worker");

    let mut doc = PolicySpec::preset("cache_aware").expect("cache_aware preset");
    doc.generation = 1;
    doc.view.block_size = Some(SPEC_BLOCK);
    let (engine, task) = InProcess::start(
        AppliedSpec::validate(&doc).expect("valid spec"),
        WorkerData::of(registry as _, None, None),
    );
    let task = spawned(task).await;

    let prompt: Vec<u32> = (1..=64).collect();
    let hashes =
        DecisionEngine::prompt_hashes(engine, MODEL, Some(&prompt), None, HashSeeds::PLAIN);
    let mut facts = RequestFacts::default();
    hashes.write_to(&mut facts);
    assert_eq!(engine.affinity().block_size(MODEL), None);
    assert_eq!(facts.block_size, SPEC_BLOCK);
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn the_frame_states_canary_ring_positions_for_a_canary_with_a_ring_of_its_own() {
    let mut peer = Peer::speaking(32, 3);
    peer.read_hello().await;
    let keyed = [("x-smg-routing-key", "conv-1")];
    let taken = [("x-smg-routing-key", "conv-1"), ("x-canary", "on")];
    let tokens: Vec<u32> = (0..128).collect();
    let short: Vec<u32> = (0..16).collect();
    let ring: &dyn LentRing = &ByLength;
    let text = "conv-1".len() as u64;
    let head = 2_000 + text;

    let mut doc = PolicySpec::preset("consistent_hashing").expect("preset");
    let prefix = PolicySpec::preset("prefix_hash")
        .expect("preset")
        .profiles
        .into_values()
        .next()
        .expect("profile");
    let turns = PolicySpec::preset("round_robin")
        .expect("preset")
        .profiles
        .into_values()
        .next()
        .expect("profile");
    doc.view.headers.push("x-canary".to_owned());
    doc.profiles.insert("zz-next".into(), prefix);
    doc.profiles.insert("turns".into(), turns);
    doc.bindings[0].canary = serde_json::from_value(serde_json::json!({
        "profile": "zz-next",
        "header": { "name": "x-canary", "values": ["on"] }
    }))
    .ok();
    doc.bindings[0].profile_override =
        serde_json::from_value(serde_json::json!("allowed")).expect("allowed");
    doc.generation = 1;
    let stages = StageRegistry::builtin()
        .lending_rings()
        .asking_by_placing_calls()
        .naming_profiles();
    let spec = AppliedSpec::validate_in(&doc, &stages, &[]).expect("validates");
    let host = Host::of(InProcess::new(spec), 2, &peer);

    fn req<'a>(
        host: &'a Host,
        ring: &'a dyn LentRing,
        id: &'a str,
        headers: &'a dyn HeaderRead,
        ids: &'a [u32],
    ) -> PlaceRequest<'a> {
        PlaceRequest {
            request_id: Some(id),
            prompt: Prompt {
                tokens: Some(ids),
                ..Prompt::NONE
            },
            headers,
            ring: Some(ring),
            ..host.request()
        }
    }
    let frame_naming = |host: &Host, peer: &mut Peer, request: &PlaceRequest<'_>, name: &[u8]| {
        let ask =
            host.engine
                .place_asked_overriding(&host.link, &host.objects, request, name, WAIT);
        assert!(poll(pin!(ask)).is_pending(), "the ask waits");
        let Poll::Ready(Some(sent)) = poll(pin!(peer.requests.next())) else {
            panic!("an ask went out");
        };
        sent
    };

    let base = host.frame(&mut peer, &req(&host, ring, "\u{1}", &keyed, &tokens));
    assert_eq!(base.facts.as_ref().expect("facts").ring_positions, [text]);
    assert!(
        base.canary_ring_positions.is_empty(),
        "baseline leaves canary empty"
    );

    let hit = host.frame(&mut peer, &req(&host, ring, "\u{2}", &taken, &tokens));
    assert_eq!(hit.facts.as_ref().expect("facts").ring_positions, [text]);
    assert_eq!(hit.canary_ring_positions, [head], "canary carries head");

    let overridden = frame_naming(
        &host,
        &mut peer,
        &req(&host, ring, "\u{3}", &taken, &tokens),
        b"turns",
    );
    assert!(
        overridden.canary_ring_positions.is_empty(),
        "override to other profile skips canary"
    );

    let own_name = frame_naming(
        &host,
        &mut peer,
        &req(&host, ring, "\u{4}", &taken, &tokens),
        b"consistent_hashing",
    );
    assert_eq!(
        own_name.canary_ring_positions,
        [head],
        "naming own profile keeps canary"
    );

    let mut matched = doc.clone();
    let mut fallback = matched.bindings[0].clone();
    fallback.canary = None;
    matched.bindings[0].matcher.prompt_tokens =
        serde_json::from_value(serde_json::json!({ "min": 64 })).ok();
    matched.bindings.push(fallback);
    let spec = AppliedSpec::validate_in(&matched, &stages, &[]).expect("matched validates");
    let matched_host = Host::of(InProcess::new(spec), 2, &peer);
    let long_hit = matched_host.frame(
        &mut peer,
        &req(&matched_host, ring, "\u{5}", &taken, &tokens),
    );
    assert_eq!(
        long_hit.canary_ring_positions,
        [head],
        "matched long canary"
    );
    let short_miss = matched_host.frame(
        &mut peer,
        &req(&matched_host, ring, "\u{6}", &taken, &short),
    );
    assert!(
        short_miss.canary_ring_positions.is_empty(),
        "matched short fallback"
    );

    let mut shared = doc;
    shared.bindings[0].canary =
        serde_json::from_value(serde_json::json!({ "profile": "zz-next", "percent": 50 })).ok();
    let spec = AppliedSpec::validate_in(&shared, &stages, &[]).expect("share validates");
    let share_host = Host::of(InProcess::new(spec), 2, &peer);
    crate::same_seeds_each_run(0);
    let mut counts = [0_u32; 2];
    for id in 7_u8..23 {
        let name = char::from(id).to_string();
        let sent = share_host.frame(&mut peer, &req(&share_host, ring, &name, &(), &tokens));
        let seed = sent.facts.as_ref().expect("facts").seed;
        let expected = crate::Draw::for_stage(seed, "canary").next_u64() % 100 < 50;
        assert_eq!(
            !sent.canary_ring_positions.is_empty(),
            expected,
            "keyless share draw matches frame seed {seed}"
        );
        counts[usize::from(expected)] += 1;
    }
    assert!(
        counts[0] > 0 && counts[1] > 0,
        "both sides drawn: {counts:?}"
    );
}
