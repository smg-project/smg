use super::{
    super::overriding::{naming, spec, DECLINED},
    *,
};
use crate::{
    document::spec::{Bounds, Override, ProfileNames},
    service::protocol::frame_ranges::MAX_NAMED_PROFILE,
};

fn allowed(workers: usize, peer: &Peer) -> Host {
    let document = spec(r#"{ "profile": "first", "override": "allowed" }"#);
    Host::of(naming(&document), workers, peer)
}

fn under<'a>(host: &'a Host, id: &'a str) -> PlaceRequest<'a> {
    PlaceRequest {
        request_id: Some(id),
        ..host.request()
    }
}

fn naming_ask<'h>(
    host: &'h Host,
    request: &PlaceRequest<'_>,
    name: &[u8],
) -> impl Future<Output = Asked<'h, Members>> + Send + use<'h> {
    host.engine
        .place_asked_overriding(&host.link, &host.objects, request, name, WAIT)
}

fn frame_naming(
    host: &Host,
    peer: &mut Peer,
    request: &PlaceRequest<'_>,
    name: &[u8],
) -> proto::DecideRequest {
    let ask = naming_ask(host, request, name);
    assert!(poll(pin!(ask)).is_pending(), "the ask waits");
    let Poll::Ready(Some(sent)) = poll(pin!(peer.requests.next())) else {
        panic!("an ask went out");
    };
    sent
}

#[tokio::test(start_paused = true)]
async fn a_frame_states_the_profile_its_request_names() {
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = allowed(3, &peer);
    let sent = frame_naming(&host, &mut peer, &under(&host, "\u{1}"), b"turns");
    assert_eq!(sent.named_profile, b"turns");
    let sent = host.frame(&mut peer, &under(&host, "\u{2}"));
    assert!(sent.named_profile.is_empty(), "a request that names none");
    let sent = frame_naming(&host, &mut peer, &under(&host, "\u{3}"), b"");
    assert!(sent.named_profile.is_empty(), "an empty name names none");

    let longest = vec![b'n'; MAX_NAMED_PROFILE];
    let sent = frame_naming(&host, &mut peer, &under(&host, "\u{4}"), &longest);
    assert_eq!(
        sent.named_profile, longest,
        "the longest name a frame carries"
    );
    let longer = vec![b'n'; MAX_NAMED_PROFILE + 1];
    let request = under(&host, "\u{5}");
    let asked = naming_ask(&host, &request, &longer).await;
    let unsent = poll(pin!(peer.requests.next())).is_pending();
    assert!(unsent, "a longer name crosses in no frame");
    assert!(asked.unavailable().is_none(), "the call's own rule");
    assert_eq!(asked.place(&request).err(), Some(DECLINED));

    let mut old = Peer::speaking(1, 2);
    old.read_hello().await;
    let host = allowed(3, &old);
    let sent = frame_naming(&host, &mut old, &host.request(), b"turns");
    assert!(sent.named_profile.is_empty(), "protocol 2 reads no name");
}

#[tokio::test(start_paused = true)]
async fn the_hosts_engine_decides_a_named_request_by_its_name() {
    let mut peer = Peer::speaking(4, 3);
    peer.read_hello().await;
    let host = allowed(4, &peer);
    let busy = || Answer::Busy(proto::Busy::default());
    let request = host.request();
    let ask = naming_ask(&host, &request, b"turns");
    let (sent, asked) = host.answered(&mut peer, ask, busy(), None).await;
    assert_eq!(sent.named_profile, b"turns");
    let placement = asked.place(&request).expect("a placement");
    assert_eq!(placement.profile, "turns", "the name decides");
    drop(placement);
    let (_, asked) = host.asked(&mut peer, &request, busy()).await;
    let placement = asked.place(&request).expect("a placement");
    assert_eq!(placement.profile, "first", "the binding's own profile");
    drop(placement);
    let ask = naming_ask(&host, &request, b"nobody");
    let (_, asked) = host.answered(&mut peer, ask, busy(), None).await;
    assert_eq!(asked.place(&request).err(), Some(DECLINED));

    peer.end_session().await;
    let asked = naming_ask(&host, &request, b"turns").await;
    let placement = asked.place(&request).expect("a placement");
    assert_eq!(placement.profile, "turns", "with no session");
    drop(placement);
    let asked = naming_ask(&host, &request, b"nobody").await;
    assert_eq!(asked.place(&request).err(), Some(DECLINED));
}

/// Omitting `override` locks the binding.
fn later_pair(number: u64, allowed: bool) -> PolicySpec {
    let word = if allowed {
        r#", "override": "allowed""#
    } else {
        ""
    };
    let text = format!(
        r#"{{
            "apiVersion": "smg.policy/v1",
            "generation": {number},
            "profiles": {{
                "first": {{ "filter": ["healthy"], "pick": "passthrough" }},
                "turns": {{ "filter": ["healthy"], "pick": "round-robin" }}
            }},
            "bindings": [{{
                "plan": "pd-pair",
                "profile": {{ "prefill": "first", "decode": "first" }}{word}
            }}]
        }}"#
    );
    let mut document: PolicySpec = serde_json::from_str(&text).expect("the spec parses");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document
}

/// The lease has no name. Decode looks up the saved number in the current spec. A locked binding
/// here drops the name. Even the default matters because the controller's default may differ.
#[tokio::test(start_paused = true)]
async fn a_pairs_decode_call_states_the_name_its_placement_kept() {
    type Turn = (Option<bool>, &'static [u8], &'static [u8]);
    let turns: [Turn; 6] = [
        (None, b"turns", b"turns"),
        (Some(true), b"turns", b"turns"),
        (Some(false), b"turns", b""),
        (None, b"first", b"first"),
        (Some(true), b"first", b"first"),
        (Some(false), b"first", b""),
    ];
    for (next, name, stated) in turns {
        let mut peer = Peer::speaking(2, 3);
        peer.read_hello().await;
        let engine = naming(&later_pair(1, true));
        let pair = PairHost::of(engine, 3, 0, &peer).paired_with_all();
        let (host, request) = (&pair.host, again(&pair));
        let told = pairs_under(&[pair.rows(0)], &[proto::Side::Prefill]);
        let ask = naming_ask(host, &request, name);
        let (sent, asked) = host.answered(&mut peer, ask, told, None).await;
        assert_eq!(sent.named_profile, name, "{next:?}: the first ask");
        assert!(sent.decode_later, "{next:?}: the later decode");
        let mut placement = asked.place(&request).expect("a placement");
        assert!(placement.decode_chosen(), "{next:?}");
        placement.sent(Side::Prefill);
        let Frame::Dispatched(_) = report(&mut peer).await else {
            panic!("the prefill's dispatch");
        };

        if let Some(allowed) = next {
            let catalog = StageRegistry::builtin().naming_profiles();
            let spec = AppliedSpec::validate_in(&later_pair(2, allowed), &catalog, &[]);
            let applied = host.engine.apply(spec.expect("the document validates"));
            applied.expect("a number above the standing one");
        }
        let ask = placement.decode_asked(&host.objects, &request, WAIT);
        let decode = (pair.rows(0).0, pair.rows(1).1);
        let told = pairs_under(&[decode], &[proto::Side::Decode]);
        let (sent, asked) = host.answered(&mut peer, ask, told, None).await;
        assert_eq!(sent.decode_of, Some(LEASE), "{next:?}");
        let turn = String::from_utf8_lossy(name);
        assert_eq!(
            sent.named_profile, stated,
            "{next:?} {turn}: the decode call"
        );
        placement.decode_placed(asked, &request).expect("a decode");
    }
}

fn rings_allowed(own: &str) -> PolicySpec {
    let mut document = PolicySpec::preset("prefix_hash").expect("a built-in preset");
    document.generation = 1;
    for other in ["consistent_hashing", "round_robin"] {
        let other = PolicySpec::preset(other).expect("a built-in preset");
        document.profiles.extend(other.profiles);
    }
    let binding = &mut document.bindings[0];
    binding.profile = Some(own.into());
    binding.profile_override = Override::Allowed;
    document
}

#[tokio::test(start_paused = true)]
async fn the_frame_of_a_request_that_names_its_profile_states_the_deciding_documents_list() {
    let mut peer = Peer::speaking(20, 3);
    peer.read_hello().await;
    let keyed = [("x-smg-routing-key", "conv-1")];
    let tokens: Vec<u32> = (0..64).collect();
    let mut asks = 0_u8;
    let mut places = |own: &str, headers: &dyn HeaderRead, name: &str| {
        let host = Host::of(naming(&rings_allowed(own)), 3, &peer);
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
            ring: Some(ring),
            ..host.request()
        };
        let sent = frame_naming(&host, &mut peer, &request, name.as_bytes());
        assert_eq!(sent.named_profile, name.as_bytes(), "the name crosses");
        sent.facts.expect("the request's facts").ring_positions
    };
    let text = "conv-1".len() as u64;
    let (prefix, plain, turns) = ("prefix_hash", "consistent_hashing", "round_robin");
    let heads = places(prefix, &(), "");
    assert!(!heads.is_empty(), "the prompt's heads");
    assert_eq!(places(prefix, &keyed, ""), [2_000 + text], "the key's head");
    assert_eq!(places(prefix, &(), prefix), heads, "its own: the heads");
    assert_eq!(places(prefix, &keyed, prefix), [2_000 + text], "its own");
    assert!(places(prefix, &(), plain).is_empty(), "no value, no place");
    assert_eq!(places(prefix, &keyed, plain), [text], "the value's place");
    assert_eq!(places(turns, &(), prefix), heads, "the named form's heads");
    assert_eq!(places(turns, &keyed, prefix), [2_000 + text], "its head");
    assert_eq!(places(turns, &keyed, plain), [text], "the value's place");
    for name in ["", turns] {
        assert!(places(turns, &keyed, name).is_empty(), "{name}: no ring");
    }
    for name in ["", plain, prefix] {
        assert_eq!(places(plain, &keyed, name), [text], "{name}: the value");
        assert!(places(plain, &(), name).is_empty(), "{name}: no value");
    }
}

/// Both bindings allow overrides. `long` matches at least 32 token IDs and `short` takes the rest.
fn two_rings_allowed(long: &str, short: &str) -> PolicySpec {
    let mut document = rings_allowed(short);
    let mut first = document.bindings[0].clone();
    first.profile = Some(long.into());
    first.matcher.prompt_tokens = Some(Bounds {
        min: Some(32),
        max: None,
    });
    document.bindings.insert(0, first);
    document
}

#[tokio::test(start_paused = true)]
async fn a_named_requests_frame_is_asked_by_its_own_binding_under_two_ring_rules() {
    let mut peer = Peer::speaking(6, 3);
    peer.read_hello().await;
    let keyed = [("x-smg-routing-key", "conv-1")];
    let tokens: Vec<u32> = (0..24).collect();
    let text = "conv-1".len() as u64;
    let (prefix, plain) = ("prefix_hash", "consistent_hashing");
    let mut asks = 0_u8;
    for (long, short) in [(plain, prefix), (prefix, plain)] {
        let catalog = StageRegistry::builtin()
            .lending_rings()
            .asking_by_placing_calls()
            .naming_profiles();
        let spec = AppliedSpec::validate_in(&two_rings_allowed(long, short), &catalog, &[]);
        let host = Host::of(
            InProcess::new(spec.expect("the document validates")),
            3,
            &peer,
        );
        let mut places = |name: &str| {
            asks += 1;
            let id = char::from(asks).to_string();
            let ring: &dyn LentRing = &ByLength;
            let request = PlaceRequest {
                request_id: Some(&id),
                prompt: Prompt {
                    tokens: Some(&tokens),
                    ..Prompt::NONE
                },
                headers: &keyed,
                ring: Some(ring),
                ..host.request()
            };
            let sent = frame_naming(&host, &mut peer, &request, name.as_bytes());
            sent.facts.expect("the request's facts").ring_positions
        };
        if short == prefix {
            for name in ["", prefix] {
                assert_eq!(places(name), [2_000 + text], "{long}: {name}: the head");
            }
            assert_eq!(places(plain), [text], "{long}: {plain}: the value");
        } else {
            for name in ["", plain, prefix] {
                assert_eq!(places(name), [text], "{long}: {name}: the value");
            }
        }
    }
}

/// Only prompts of at least eight tokens may override the pair's profile. The fallback binding
/// stays locked.
fn named_by_size(own: &str) -> InProcess {
    let ring = "consistent_hashing";
    let mut document = PolicySpec::pair_presets(ring, ring).expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document.profiles.clear();
    for (name, preset) in [("ring", ring), ("turns", "round_robin")] {
        let mut stock = PolicySpec::preset(preset).expect("a built-in preset");
        let profile = stock.profiles.remove(preset).expect("the preset's profile");
        document.profiles.insert(name.to_owned(), profile);
    }
    let sides = ["prefill", "decode"].map(|side| (side.to_owned(), own.to_owned()));
    document.bindings[0].profile = Some(ProfileNames::Sides(sides.into()));
    let rest = document.bindings[0].clone();
    let first = &mut document.bindings[0];
    first.matcher.prompt_tokens = Some(Bounds {
        min: Some(8),
        max: None,
    });
    first.profile_override = Override::Allowed;
    document.bindings.push(rest);
    let catalog = StageRegistry::builtin()
        .keying_by_binding()
        .naming_profiles();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    InProcess::new(applied.expect("the document validates"))
}

#[tokio::test(start_paused = true)]
async fn a_pair_that_names_its_profile_states_its_later_decode_by_that_profile() {
    let headers = [(target::TARGET, "1")];
    let tokens = [7_u32; 8];
    let mut asks = 0_u8;
    let mut said = Vec::new();
    for (own, other) in [("turns", "ring"), ("ring", "turns")] {
        let mut peer = Peer::speaking(3, 3);
        peer.read_hello().await;
        let pair = PairHost::of(named_by_size(own), 2, 0, &peer).paired_with_all();
        for name in [other, "", own] {
            asks += 1;
            let id = char::from(asks).to_string();
            let request = PlaceRequest {
                request_id: Some(&id),
                headers: &headers,
                prompt: Prompt {
                    tokens: Some(&tokens[..]),
                    ..Prompt::NONE
                },
                ..again(&pair)
            };
            let sent = frame_naming(&pair.host, &mut peer, &request, name.as_bytes());
            assert_eq!(sent.named_profile, name.as_bytes(), "the name crosses");
            said.push((own, name, sent.named_worker, sent.decode_later));
        }
    }
    let number = Some(1);
    let stated = [
        ("turns", "ring", number, false),
        ("turns", "", number, true),
        ("turns", "turns", number, true),
        ("ring", "turns", number, true),
        ("ring", "", number, false),
        ("ring", "ring", number, false),
    ];
    assert_eq!(said, stated, "own, named, the number, the later decode");

    let mut old = Peer::speaking(1, 2);
    old.read_hello().await;
    let pair = PairHost::of(named_by_size("turns"), 2, 0, &old).paired_with_all();
    let request = PlaceRequest {
        headers: &headers,
        prompt: Prompt {
            tokens: Some(&tokens[..]),
            ..Prompt::NONE
        },
        ..again(&pair)
    };
    let sent = frame_naming(&pair.host, &mut old, &request, b"ring");
    assert!(sent.named_profile.is_empty(), "protocol 2 reads no name");
    assert_eq!((sent.named_worker, sent.decode_later), (number, true));
}

/// The view retains the ring's target source even when both sides use `turns`.
fn named_three(own: &str) -> InProcess {
    let ring = "consistent_hashing";
    let mut document = PolicySpec::epd_presets("round_robin", ring, ring).expect("presets");
    document.generation = 1;
    document.profiles.retain(|name, _| name == "encode");
    for (name, preset) in [("ring", ring), ("turns", "round_robin")] {
        let mut stock = PolicySpec::preset(preset).expect("a built-in preset");
        let profile = stock.profiles.remove(preset).expect("the preset's profile");
        document.profiles.insert(name.to_owned(), profile);
    }
    let binding = &mut document.bindings[0];
    let Some(ProfileNames::Sides(sides)) = &mut binding.profile else {
        panic!("expected profiles by side");
    };
    for side in ["prefill", "decode"] {
        sides.insert(side.to_owned(), own.to_owned());
    }
    binding.profile_override = Override::Allowed;
    naming(&document)
}

#[tokio::test(start_paused = true)]
async fn an_encode_request_that_names_its_profile_is_read_by_that_profiles_sides() {
    let headers = [(target::TARGET, "1")];
    let keys = [Identity::NONE];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let mut asks = 0_u8;
    let mut said = Vec::new();
    for (own, other) in [("turns", "ring"), ("ring", "turns")] {
        let mut peer = Peer::speaking(3, 3);
        peer.read_hello().await;
        let pair = PairHost::of(named_three(own), 2, 2, &peer);
        let lists = pair.lists(&Open);
        let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS; 2], &[1, 1]);
        for name in [other, "", own] {
            asks += 1;
            let id = char::from(asks).to_string();
            let request = PlaceRequest {
                request_id: Some(&id),
                headers: &headers,
                encode: Some(items),
                ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
            };
            let ask = naming_ask(&pair.host, &request, name.as_bytes());
            let frame = match poll(pin!(ask)) {
                Poll::Ready(asked) => {
                    let unsent = poll(pin!(peer.requests.next())).is_pending();
                    assert!(unsent, "{own}, {name}: no frame went out");
                    assert!(asked.unavailable().is_none(), "the call's own rule");
                    let placed = |placed: Placement<'_>| {
                        (placed.profile.to_owned(), placed.worker.url().to_owned())
                    };
                    let engine = pair.host.engine;
                    let by_name = engine.place_overriding(&request, name.as_bytes());
                    let by_name = by_name.map(placed);
                    assert_eq!(asked.place(&request).map(placed), by_name);
                    None
                }
                Poll::Pending => {
                    let Poll::Ready(Some(sent)) = poll(pin!(peer.requests.next())) else {
                        panic!("an ask went out");
                    };
                    assert_eq!(sent.named_profile, name.as_bytes(), "the name crosses");
                    Some((sent.named_worker, sent.encode.is_some()))
                }
            };
            said.push((own, name, frame));
        }
    }
    let asked = Some((Some(1), true));
    let stated = [
        ("turns", "ring", None),
        ("turns", "", asked),
        ("turns", "turns", asked),
        ("ring", "turns", asked),
        ("ring", "", None),
        ("ring", "ring", None),
    ];
    assert_eq!(
        said, stated,
        "own, named, and the frame of one that is asked"
    );
}

#[tokio::test(start_paused = true)]
async fn a_remote_pair_keeps_its_profile_when_the_gateway_matches_a_locked_cold_binding() {
    let spec_at = |number: u64, fallback_allowed: bool| {
        let ovr = if fallback_allowed {
            r#", "override": "allowed""#
        } else {
            ""
        };
        let text = format!(
            r#"{{
                "apiVersion": "smg.policy/v1",
                "generation": {number},
                "profiles": {{
                    "first": {{ "filter": ["healthy"], "pick": "passthrough" }},
                    "turns": {{ "filter": ["healthy"], "pick": "round-robin" }}
                }},
                "bindings": [
                    {{
                        "match": {{ "model": "{MODEL}", "uncached_tokens": {{ "min": 64 }} }},
                        "plan": "pd-pair",
                        "profile": {{ "prefill": "first", "decode": "first" }}
                    }},
                    {{
                        "match": {{ "model": "{MODEL}" }},
                        "plan": "pd-pair",
                        "profile": {{ "prefill": "first", "decode": "first" }}{ovr}
                    }}
                ]
            }}"#
        );
        let mut document: PolicySpec = serde_json::from_str(&text).expect("the spec parses");
        document.plans.pd_pair.decode = DecodePick::AfterPrefill;
        document
    };
    let catalog = StageRegistry::builtin()
        .asking_by_placing_calls()
        .naming_profiles();
    let tokens: Vec<u32> = (0..128).collect();
    let turns: [(Option<bool>, &[u8], &[u8]); 3] = [
        (None, b"turns", b"turns"),
        (None, b"nobody", b""),
        (Some(false), b"turns", b""),
    ];
    for (next, name, expected_decode) in turns {
        let mut peer = Peer::speaking(2, 3);
        peer.read_hello().await;
        let applied = AppliedSpec::validate_in(&spec_at(1, true), &catalog, &[])
            .expect("the document validates");
        let pair = PairHost::of(InProcess::new(applied), 3, 0, &peer).paired_with_all();
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tokens),
                ..Prompt::NONE
            },
            ..again(&pair)
        };
        let told = pairs_under(&[pair.rows(0)], &[proto::Side::Prefill]);
        let ask = naming_ask(&pair.host, &request, name);
        let (sent, asked) = pair.host.answered(&mut peer, ask, told, None).await;
        assert_eq!(sent.named_profile, name);
        assert!(sent.decode_later);
        let mut placement = asked.place(&request).expect("a placement");
        assert!(placement.decode_chosen());
        placement.sent(Side::Prefill);
        let Frame::Dispatched(_) = report(&mut peer).await else {
            panic!("the prefill's dispatch");
        };
        if let Some(allowed) = next {
            let applied = AppliedSpec::validate_in(&spec_at(2, allowed), &catalog, &[])
                .expect("the document validates");
            pair.host.engine.apply(applied).expect("applied");
        }
        let ask = placement.decode_asked(&pair.host.objects, &request, WAIT);
        let decode = (pair.rows(0).0, pair.rows(1).1);
        let told = pairs_under(&[decode], &[proto::Side::Decode]);
        let (sent, asked) = pair.host.answered(&mut peer, ask, told, None).await;
        assert_eq!(sent.decode_of, Some(LEASE));
        assert_eq!(
            sent.named_profile,
            expected_decode,
            "next={next:?} name={}",
            String::from_utf8_lossy(name)
        );
        placement.decode_placed(asked, &request).expect("a decode");
    }
}

#[tokio::test(start_paused = true)]
async fn a_named_frame_keeps_common_prefix_positions_under_uncached_tokens() {
    let mut document = rings_allowed("prefix_hash");
    let mut locked = document.bindings[0].clone();
    locked.profile_override = Override::Locked;
    document.bindings[0].matcher.uncached_tokens = Some(Bounds {
        min: Some(64),
        max: None,
    });
    document.bindings.push(locked);
    let catalog = StageRegistry::builtin()
        .lending_rings()
        .asking_by_placing_calls()
        .naming_profiles();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates");
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(InProcess::new(applied), 3, &peer);
    let tokens: Vec<u32> = (0..128).collect();
    let mut asks = 0_u8;
    let mut places = |name: &str| {
        asks += 1;
        let id = char::from(asks).to_string();
        let ring: &dyn LentRing = &ByLength;
        let request = PlaceRequest {
            request_id: Some(&id),
            prompt: Prompt {
                tokens: Some(&tokens),
                ..Prompt::NONE
            },
            ring: Some(ring),
            ..host.request()
        };
        let sent = frame_naming(&host, &mut peer, &request, name.as_bytes());
        assert_eq!(sent.named_profile, name.as_bytes());
        sent.facts.expect("facts").ring_positions
    };
    let heads = places("");
    assert!(!heads.is_empty(), "unnamed prefix positions");
    assert_eq!(places("nobody"), heads, "unknown name keeps common prefix");
    assert_eq!(
        places("round_robin"),
        heads,
        "non-ring name keeps common prefix for locked fallback"
    );
    assert_eq!(places("prefix_hash"), heads, "own name keeps common prefix");
}

#[tokio::test(start_paused = true)]
async fn a_named_prefix_override_on_a_prompt_tokens_model_keeps_its_own_ring_beside_another_models_estimate(
) {
    let text = format!(
        r#"{{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "view": {{ "max_block_hashes": 128 }},
            "profiles": {{
                "p256": {{ "filter": ["healthy"], "score": [{{ "consistent-hash": {{ "prefix_tokens": 256 }} }}], "pick": "best" }},
                "p512": {{ "filter": ["healthy"], "score": [{{ "consistent-hash": {{ "prefix_tokens": 512 }} }}], "pick": "best" }}
            }},
            "bindings": [
                {{ "match": {{ "model": "{MODEL}", "prompt_tokens": {{ "min": 1000 }} }}, "profile": "p256", "override": "allowed" }},
                {{ "match": {{ "model": "{MODEL}" }}, "profile": "p256" }},
                {{ "match": {{ "model": "other-model", "uncached_tokens": {{ "min": 64 }} }}, "profile": "p256", "override": "allowed" }},
                {{ "match": {{ "model": "other-model" }}, "profile": "p256" }}
            ]
        }}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("the spec parses");
    let catalog = StageRegistry::builtin()
        .lending_rings()
        .asking_by_placing_calls()
        .naming_profiles();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates");
    let mut peer = Peer::speaking(8, 3);
    peer.read_hello().await;
    let host = Host::of(InProcess::new(applied), 3, &peer);
    let long_tokens: Vec<u32> = (0..1024).collect();
    let short_tokens: Vec<u32> = (0..512).collect();
    let mut asks = 0_u8;
    let mut places = |tokens: &[u32], name: &str| {
        asks += 1;
        let id = char::from(asks).to_string();
        let ring: &dyn LentRing = &ByLength;
        let request = PlaceRequest {
            request_id: Some(&id),
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            ring: Some(ring),
            ..host.request()
        };
        let sent = frame_naming(&host, &mut peer, &request, name.as_bytes());
        assert_eq!(sent.named_profile, name.as_bytes());
        sent.facts.expect("facts").ring_positions
    };
    let own_256 = places(&long_tokens, "");
    let named_512 = places(&long_tokens, "p512");
    assert_ne!(
        named_512, own_256,
        "a prompt_tokens model must send its named 512-token prefix positions"
    );
    assert_eq!(
        places(&short_tokens, "p512"),
        places(&short_tokens, ""),
        "a locked fallback on the prompt_tokens model keeps its own 256-token positions"
    );
}

#[tokio::test(start_paused = true)]
async fn a_locked_prompt_tokens_pair_does_not_save_a_profile_from_another_models_estimate() {
    let text = format!(
        r#"{{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": {{
                "first": {{ "filter": ["healthy"], "pick": "passthrough" }},
                "turns": {{ "filter": ["healthy"], "pick": "round-robin" }}
            }},
            "bindings": [
                {{
                    "match": {{ "model": "{MODEL}", "prompt_tokens": {{ "min": 100 }} }},
                    "plan": "pd-pair",
                    "profile": {{ "prefill": "first", "decode": "first" }}
                }},
                {{
                    "match": {{ "model": "{MODEL}" }},
                    "plan": "pd-pair",
                    "profile": {{ "prefill": "first", "decode": "first" }},
                    "override": "allowed"
                }},
                {{
                    "match": {{ "model": "other-model", "uncached_tokens": {{ "min": 64 }} }},
                    "plan": "pd-pair",
                    "profile": {{ "prefill": "first", "decode": "first" }}
                }},
                {{
                    "match": {{ "model": "other-model" }},
                    "plan": "pd-pair",
                    "profile": {{ "prefill": "first", "decode": "first" }},
                    "override": "allowed"
                }}
            ]
        }}"#
    );
    let mut document: PolicySpec = serde_json::from_str(&text).expect("the spec parses");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let catalog = StageRegistry::builtin()
        .asking_by_placing_calls()
        .naming_profiles();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates");
    let mut peer = Peer::speaking(4, 3);
    peer.read_hello().await;
    let pair = PairHost::of(InProcess::new(applied), 3, 0, &peer).paired_with_all();
    let tokens: Vec<u32> = (0..128).collect();
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tokens),
            ..Prompt::NONE
        },
        ..again(&pair)
    };
    let told = pairs_under(&[pair.rows(0)], &[proto::Side::Prefill]);
    let ask = naming_ask(&pair.host, &request, b"turns");
    let (sent, asked) = pair.host.answered(&mut peer, ask, told, None).await;
    assert_eq!(sent.named_profile, b"turns");
    let mut placement = asked.place(&request).expect("a placement");
    placement.sent(Side::Prefill);
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("the prefill's dispatch");
    };
    let ask = placement.decode_asked(&pair.host.objects, &request, WAIT);
    let decode = (pair.rows(0).0, pair.rows(1).1);
    let told = pairs_under(&[decode], &[proto::Side::Decode]);
    let (sent, asked) = pair.host.answered(&mut peer, ask, told, None).await;
    assert!(
        sent.named_profile.is_empty(),
        "a locked prompt_tokens binding must not save a profile from an unrelated model's estimate"
    );
    placement.decode_placed(asked, &request).expect("a decode");
}

#[tokio::test(start_paused = true)]
async fn a_sole_uncached_max_pair_keeps_its_profile_when_the_gateway_misses_locally() {
    let text = format!(
        r#"{{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": {{
                "first": {{ "filter": ["healthy"], "pick": "passthrough" }},
                "turns": {{ "filter": ["healthy"], "pick": "round-robin" }}
            }},
            "bindings": [
                {{
                    "match": {{ "model": "{MODEL}", "uncached_tokens": {{ "max": 64 }} }},
                    "plan": "pd-pair",
                    "profile": {{ "prefill": "first", "decode": "first" }},
                    "override": "allowed"
                }}
            ]
        }}"#
    );
    let mut document: PolicySpec = serde_json::from_str(&text).expect("the spec parses");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let catalog = StageRegistry::builtin()
        .asking_by_placing_calls()
        .naming_profiles();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates");
    let mut peer = Peer::speaking(4, 3);
    peer.read_hello().await;
    let pair = PairHost::of(InProcess::new(applied), 3, 0, &peer).paired_with_all();
    let tokens: Vec<u32> = (0..128).collect();
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tokens),
            ..Prompt::NONE
        },
        ..again(&pair)
    };
    let told = pairs_under(&[pair.rows(0)], &[proto::Side::Prefill]);
    let ask = naming_ask(&pair.host, &request, b"turns");
    let (sent, asked) = pair.host.answered(&mut peer, ask, told, None).await;
    assert_eq!(sent.named_profile, b"turns");
    assert!(sent.decode_later);
    let mut placement = asked.place(&request).expect("a placement");
    assert!(placement.decode_chosen());
    placement.sent(Side::Prefill);
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("the prefill's dispatch");
    };
    let ask = placement.decode_asked(&pair.host.objects, &request, WAIT);
    let decode = (pair.rows(0).0, pair.rows(1).1);
    let told = pairs_under(&[decode], &[proto::Side::Decode]);
    let (sent, asked) = pair.host.answered(&mut peer, ask, told, None).await;
    assert_eq!(sent.decode_of, Some(LEASE));
    assert_eq!(
        sent.named_profile, b"turns",
        "sole uncached_tokens.max binding must keep its accepted profile on deferred decode"
    );
    placement.decode_placed(asked, &request).expect("a decode");
}
