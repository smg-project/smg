//! Cases of what a frame states of its request: the request as a
//! controller reads it, its worker's number, its places, its size, its
//! tenant, a pair's list, its binding's rule, key and heads, its routing
//! value and its session id, and a request that is not asked.

use super::*;
use crate::{document::PolicySettings, tracking::KeyRead};

/// A prompt's entry that names no key: the request states one.
struct Unnamed;

impl PromptEntry for Unnamed {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        None
    }
}

/// The frame states the request as a controller reads it. The workers it
/// tried cross by their records' ids, and one the holder knows no record
/// of by nothing. The prompt's blocks are hashed into the frame, whatever
/// entry the request states for a tree its host lends. The ask goes under
/// the request's own id, else under the id its host states for it, else
/// under the value of the header its host names, else under a number of
/// the call's own; an id longer than a frame carries goes as its
/// fingerprint, and the longest one a frame carries as it is. A wait past
/// the range of the frame's field states the field's longest time.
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
    // The longest id a frame carries goes as it is.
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

/// The stock hash ring's view names a target source. The frame states
/// the number the request carries, whatever profile decides it: under
/// the stock rotation with the same source in its view, the frame states
/// the number too. Its controller says whether the profile reads it.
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
    // Under an id of its own: the first ask's stays taken while it waits.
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

/// The frame of a request that lends its host's ring states the places
/// the host's own request states on that ring, under a document whose
/// word for the request is one list of places. Under a ring that places
/// the routing value by its own text that is one place, the lender's
/// answer for the text. Under the prefix form it is the lender's answer
/// for each head, the deepest head's first: the routing value's as a
/// head, else the prompt's heads'. The wire contract spells both recipes,
/// and a controller walks its lay of the ring from the places. A request
/// that lends no ring states none, and neither does one with no routing
/// value under the plain ring, nor one under a document with no ring.
#[tokio::test(start_paused = true)]
async fn the_frame_states_the_places_its_documents_word_reads_on_a_lent_ring() {
    // A window of seven: no ask of the case is answered.
    let mut peer = Peer::new(7);
    peer.read_hello().await;
    let keyed = [("x-smg-routing-key", "conv-1")];
    let tokens: Vec<u32> = (0..64).collect();
    let mut asks = 0_u8;
    // The places the host's own request states, then its frame's.
    let mut places = |name: &str, headers: &dyn HeaderRead, lent: bool| {
        let host = Host::of(preset(name), 3, &peer);
        // Each ask under an id of its own: an earlier one's stays taken.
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
    // The prefix form: the key's place as a head, and a prompt's heads.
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

/// The frame states the size of the request's body as the request states
/// it (`DecideRequest.body_tokens`), and none for a request that states
/// none. The count its facts state is the prompt's own beside either. So
/// it is over a session of the oldest protocol too: no session holds the
/// word back.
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
        // Under an id of its own: the first ask's stays taken while it waits.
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

/// The frame states the tenant its request states, and none for a request
/// that states none: its controller passes such a frame through a limit
/// by tenant uncounted.
#[tokio::test(start_paused = true)]
async fn the_frame_states_no_tenant_for_a_request_that_states_none() {
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let host = Host::new(3, &peer);
    let sent = host.frame(&mut peer, &host.request());
    let tenant = sent.facts.map(|facts| facts.tenant);
    assert_eq!(tenant, Some(None), "no tenant stated");
    // Under an id of its own: the first ask's stays taken while it waits.
    let named = PlaceRequest {
        request_id: Some("\u{2}"),
        tenant: Some("acme"),
        ..host.request()
    };
    let sent = host.frame(&mut peer, &named);
    let tenant = sent.facts.and_then(|facts| facts.tenant);
    assert!(tenant.is_some(), "the tenant the request states");
}

/// A pair's frame states the one list of places its two sides read. Under
/// a pair of two rings of the prefix form that is the lender's answer for
/// the routing value as a head, else for each head of the prompt, as the
/// host's own request states them. A pair whose sides read the ring by two
/// words is stated a list a side by its host, and its frame states none: a
/// controller places such a pair by its stages' own rings.
#[tokio::test(start_paused = true)]
async fn a_pairs_frame_states_the_one_list_its_two_sides_read() {
    // A window of three: no ask of the case is answered.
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
    // The prefill side's places as the host's own request states them,
    // whether the decode side is stated a list of its own, and the
    // frame's places.
    let mut places = |sides: [&str; 2], headers: &dyn HeaderRead| {
        let mut document = PolicySpec::pair_presets(sides[0], sides[1]).expect("presets");
        document.generation = 1;
        let pair = PairHost::of(engine_of(&document), 2, 0, &peer);
        // Each ask under an id of its own: an earlier one's stays taken.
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
    // Two words: the prefill side by the value's text, the decode side
    // by the value as a head.
    let ((prefill, apart), sent) = places(["consistent_hashing", "prefix_hash"], &keyed);
    assert_eq!((prefill, apart), (vec![text], true), "a list a side");
    assert!(sent.is_empty(), "two lists cross in no frame");
}

/// A frame states its places by the rule of its request's own binding,
/// under a document whose two bindings read a hash ring by two rules for
/// one model. `ring` places a routing value by its own text, and `near`
/// places by a head of sixteen tokens. Prompts of 32 token ids or more are
/// the first binding's and every other request is the second's, with
/// `ring` on the long prompts and then on the short ones. The frame of
/// `ring`'s request states the one place its lender answers for the
/// value's text, and none where it bears no value. The frame of `near`'s
/// request states its heads' places as its host's own request states
/// them: the value's as a head, else its prompt's. The host's own request
/// is made by the request's own binding, and its frame is asked the same
/// word. Made by the model's first profile that reads a ring, `near`'s
/// request would state a value's place under `ring` first, and `ring`'s
/// a head's under `near` first.
#[tokio::test(start_paused = true)]
async fn the_frame_states_a_place_by_the_rule_of_its_requests_own_binding() {
    // A window of eight: no ask of the case is answered.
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
        // A gateway's catalog: it lends its ring and asks by the placing
        // calls.
        let catalog = StageRegistry::builtin()
            .lending_rings()
            .asking_by_placing_calls();
        let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
        let host = Host::of(
            InProcess::new(spec.expect("the document validates")),
            3,
            &peer,
        );
        // The places the host's own request of `ids` states, then its
        // frame's. Each ask goes under an id of its own: an earlier one's
        // stays taken.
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
        // `ring`'s prompt and `near`'s: the long one is the first binding's.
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

/// Each frame states the heads its request's own binding cuts, under a
/// document whose two bindings place by a prompt's heads at two depths for
/// one model: `near` by a head of sixteen tokens and `far` by one of
/// thirty-two. Prompts of 48 token ids or more are the first binding's and
/// every other request is the second's, with `far` on the long prompts and
/// then on the short ones. Both prompts hold more than either depth and
/// begin alike, so each rule cuts them one list: the list a document of
/// that one profile states. A frame states the list of its own binding's
/// rule, as its host's own request does. Made by the model's first profile
/// that reads a ring, both frames would state the first binding's list,
/// and a controller that decides each by its own binding would walk its
/// ring from another rule's place.
#[tokio::test(start_paused = true)]
async fn each_frame_states_the_heads_its_own_bindings_rule_cuts() {
    // A window of four: no ask of the case is answered.
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let tokens: Vec<u32> = (0..64).collect();
    let near = r#""near":{"score":[{"consistent-hash":{"prefix_tokens":16}}],"pick":"best"}"#;
    let far = r#""far":{"score":[{"consistent-hash":{"prefix_tokens":32}}],"pick":"best"}"#;
    // An engine over `profiles` and `bindings`, under a gateway's catalog:
    // it lends its ring and asks by the placing calls.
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
    // The places the host's own request of `ids` states, then its frame's
    // where one is asked. Each ask goes under an id of its own: an earlier
    // one's stays taken.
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
    // What each rule alone cuts of the long prompt, and of the short one.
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

/// Nothing of a request that is not asked is made in the first half: no
/// header is read for it, whatever its name, and the host's engine makes
/// it once, in its own call. So it is while no session stands on the link,
/// for a request with no time to wait, and for one whose hard demand the
/// session's protocol does not state. A request that is asked is made for
/// its frame.
#[tokio::test(start_paused = true)]
async fn nothing_of_a_request_that_is_not_asked_is_made() {
    fn asked_with<'a>(host: &'a Host, headers: &'a dyn HeaderRead) -> PlaceRequest<'a> {
        PlaceRequest {
            headers,
            ..host.request()
        }
    }
    let carried = [(target::TARGET, "1")];
    // A controller that reads no demand: one is known ahead of the making.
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

/// A controller's placement names the routing value the host's document
/// derives for the request stated again, as the engine's own placement
/// does, and the frame stated that value's fingerprint to the controller.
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

/// A controller's placement states no source of its request's key
/// ([`Placement::key_read`]), under a host's document whose sessions rule
/// reads that key as an override: the answer carries no word of a rule's
/// read. The placement names the key all the same. The host's own engine
/// states the source for the same request.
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

/// A frame states the key of the binding that takes its request: the
/// asking call keeps the word a controller's catalog says for its clients
/// ([`StageRegistry::keying_by_binding`]). Under a document that matches
/// by a prompt's size, a long prompt's rule reads `x-talk` and a short
/// prompt's reads `x-chat`. Each frame states the key of its own binding's
/// header: with the two values swapped, the two frames swap their keys. A
/// request that carries the other binding's header alone states no key.
#[tokio::test(start_paused = true)]
async fn the_frame_states_the_key_of_the_binding_that_takes_its_request() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-talk","x-chat"]},
        "profiles":{"turns":{"filter":["healthy"],"pick":"round-robin"}},
        "sessions":{"talk":{"sticky_header":"x-talk"},"chat":{"sticky_header":"x-chat"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"turns",
           "sessions":"talk"},
          {"match":{"model":"*"},"profile":"turns",
           "sessions":"chat"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let catalog = StageRegistry::builtin().keying_by_binding();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    // A window of six: each of the case's six asks is given no answer, and
    // holds its credit while it waits.
    let mut peer = Peer::new(6);
    peer.read_hello().await;
    let host = Host::of(
        InProcess::new(spec.expect("the document validates")),
        3,
        &peer,
    );

    // The key the frame of a request of `tokens` prompt tokens states,
    // under an id of its own: each ask before it stays taken while it
    // waits.
    let ids = [7; 300];
    let mut asked = 0_u8;
    let mut key_of = |tokens: usize, headers: &dyn HeaderRead| {
        asked += 1;
        let id = char::from(asked).to_string();
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            },
            headers,
            request_id: Some(id.as_str()),
            ..host.request()
        };
        let facts = host.frame(&mut peer, &request).facts;
        let key = facts.expect("the request's facts").session_key;
        key.and_then(|key| key.form)
    };

    let stated = [("x-talk", "t-1"), ("x-chat", "c-1")];
    let (long, short) = (key_of(300, &stated), key_of(4, &stated));
    assert!(long.is_some() && short.is_some());
    assert_ne!(long, short, "each binding reads its own header");
    let swapped = [("x-talk", "c-1"), ("x-chat", "t-1")];
    assert_eq!((key_of(300, &swapped), key_of(4, &swapped)), (short, long));
    // The other binding's header is no key of a request.
    assert_eq!(key_of(300, &[("x-chat", "c-1")]), None);
    assert_eq!(key_of(4, &[("x-talk", "t-1")]), None);
}

/// A host's engine over `document`, a plan's stock presets, stated by two
/// bindings with a sessions rule each beside a match by a prompt's size. A
/// prompt of eight token ids or more is keyed by the header `x-talk`, and
/// every other request by `x-chat`. A pair's decode is picked after its
/// prefill, and the host asks by the placing calls alone.
fn keyed_by_size(mut document: PolicySpec) -> InProcess {
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document.view.headers = vec!["x-talk".to_owned(), "x-chat".to_owned()];
    let mut long = document.bindings[0].clone();
    long.matcher.prompt_tokens = serde_json::from_str(r#"{"min":8}"#).ok();
    document.bindings.insert(0, long);
    for (at, header) in ["x-talk", "x-chat"].into_iter().enumerate() {
        let rule = format!(r#"{{"sticky_header":"{header}"}}"#);
        let rule = serde_json::from_str(&rule).expect("a sessions rule");
        document.set_rule(at, Some(rule));
    }
    let catalog = StageRegistry::builtin().asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    InProcess::new(spec.expect("the document validates"))
}

/// The key a frame states.
fn key_of(sent: proto::DecideRequest) -> Option<impl PartialEq + fmt::Debug> {
    let key = sent.facts.expect("the request's facts").session_key;
    key.and_then(|key| key.form)
}

/// Holds the keys that the two frames of three requests state, each a
/// first frame's and a decode call's: a long request, a short one, and a
/// long one whose decode call states a short prompt. Each binding reads
/// its own header. A decode call that states its first call's request
/// states its key, and one that states a short prompt states the short
/// prompts' key.
fn each_frame_states_its_own_bindings_key<K: PartialEq + fmt::Debug>(keys: &[[Option<K>; 2]]) {
    let [long, short, cut] = keys else {
        panic!("three requests");
    };
    assert!(long[0].is_some() && short[0].is_some());
    assert_ne!(long[0], short[0], "each binding reads its own header");
    assert_eq!((&long[1], &short[1]), (&long[0], &short[0]));
    assert_eq!((&cut[0], &cut[1]), (&long[0], &short[0]));
}

/// Each of a pair's two frames states the key of the binding that takes
/// its request, under a document whose pair bindings name a sessions rule
/// each beside a match by a prompt's size. A long prompt's key is the
/// value of `x-talk`, and a short prompt's the value of `x-chat`. The
/// pair's first frame states the key of its own binding's header, and the
/// controller's placement names that key. The frame of its decode call
/// is made of the request that call is handed, and states the key of that
/// request's binding: a call that states a prompt of the other binding
/// states that binding's key.
#[tokio::test(start_paused = true)]
async fn a_pairs_two_frames_state_the_key_of_the_binding_that_takes_each_request() {
    let presets = PolicySpec::pair_presets("round_robin", "round_robin");
    let engine = keyed_by_size(presets.expect("presets"));
    // A window of six: three pairs ask twice each.
    let mut peer = Peer::speaking(6, 2);
    peer.read_hello().await;
    let pair = PairHost::of(engine, 2, 0, &peer).paired_with_all();
    let host = &pair.host;

    let ids = [7; 8];
    let stated = [("x-talk", "t-1"), ("x-chat", "c-1")];
    let sized = |id: &'static str, tokens: usize| PlaceRequest {
        prompt: Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        },
        headers: &stated,
        decode_again: true,
        ..PairHost::request(id, pair.lists(&Open))
    };
    // The keys a pair's two frames state: its first call states a prompt
    // of `first` token ids, and its decode call one of `again`.
    let mut keys = Vec::new();
    for (id, first, again) in [("\u{1}", 8, 8), ("\u{2}", 7, 7), ("\u{3}", 8, 7)] {
        let request = sized(id, first);
        let told = pairs_under(&[pair.rows(0)], &[proto::Side::Prefill]);
        let (sent, asked) = host.asked_beside(&mut peer, &request, told, None).await;
        let mut placement = asked.place(&request).expect("a placement");
        // The controller's placement names the key in the clear.
        let own = if first == 8 { "t-1" } else { "c-1" };
        assert_eq!(placement.routing_key, Some(own), "ask {id:?}");
        placement.sent(Side::Prefill);
        let Frame::Dispatched(_) = report(&mut peer).await else {
            panic!("the prefill's dispatch");
        };
        let called = sized(id, again);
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

/// Each of an encode request's two frames states the key of the binding
/// that takes its request too, under `epd` bindings that name a sessions
/// rule each beside a match by a prompt's size. The request's first frame
/// states the key of its own binding's header, and the controller's
/// placement names that key. The frame of its decode call states the key
/// of the binding that call's request takes.
#[tokio::test(start_paused = true)]
async fn an_encode_requests_two_frames_state_the_key_of_the_binding_that_takes_each_request() {
    let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let engine = keyed_by_size(presets.expect("presets"));
    // A window of six: three requests ask twice each.
    let mut peer = Peer::speaking(6, 2);
    peer.read_hello().await;
    let pair = PairHost::of(engine, 2, 2, &peer).paired_with_all();
    let host = &pair.host;

    let ids = [7; 8];
    let stated = [("x-talk", "t-1"), ("x-chat", "c-1")];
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
    let sized = |id: &'static str, tokens: usize| PlaceRequest {
        prompt: Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        },
        headers: &stated,
        request_id: Some(id),
        decode_again: true,
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    // The keys a request's two frames state: its first call states a
    // prompt of `first` token ids, and its decode call one of `again`.
    let mut keys = Vec::new();
    for (id, first, again) in [("\u{1}", 8, 8), ("\u{2}", 7, 7), ("\u{3}", 8, 7)] {
        let request = sized(id, first);
        let told = pairs_under(&[pair.rows(0)], &[proto::Side::Prefill]);
        let beside = Some(placed_on(&[pair.encoder(0).0], false));
        let (sent, asked) = host.asked_beside(&mut peer, &request, told, beside).await;
        let mut placement = asked.place(&request).expect("a placement");
        // The controller's placement names the key in the clear.
        let own = if first == 8 { "t-1" } else { "c-1" };
        assert_eq!(placement.routing_key, Some(own), "ask {id:?}");
        let Frame::Dispatched(_) = report(&mut peer).await else {
            panic!("the encode side's dispatch");
        };
        placement.sent(Side::Prefill);
        let Frame::Dispatched(_) = report(&mut peer).await else {
            panic!("the prefill's dispatch");
        };
        let called = sized(id, again);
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

/// A host that issues session ids issues one where it asks its controller
/// too: the asking call makes the request as the engine's own placing call
/// does. The frame states the issued id as its request's key, which a
/// controller pins by its clients' word
/// ([`StageRegistry::issuing_session_ids`]). The second half lends the
/// request a value of its own and is answered the same id: the
/// controller's placement names it as the request's routing value. The
/// request that brings the id back under the rule's header states the
/// same key, and one that is lent no value is asked no id and states
/// none.
#[tokio::test(start_paused = true)]
async fn an_asked_request_is_issued_one_session_id_at_both_halves() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-talk"]},
        "profiles":{"turns":{"filter":["healthy"],"pick":"round-robin"}},
        "sessions":{"sticky":{"sticky_header":"x-talk","issue_session_id":true}},
        "bindings":[
          {"match":{"model":"*"},"profile":"turns",
           "sessions":"sticky"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let catalog = StageRegistry::builtin().issuing_session_ids();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    // A window of three: the first ask is answered, and each of the two
    // behind it is given no answer and holds its credit while it waits.
    let mut peer = Peer::new(3);
    peer.read_hello().await;
    let host = Host::of(
        InProcess::new(spec.expect("the document validates")),
        3,
        &peer,
    );

    // The first half: the frame's key is the id its value was issued.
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

    // The second half: a new value over the same own id, the same id.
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

    // The key the frame of a request with `headers` states, under an id of
    // its own.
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
