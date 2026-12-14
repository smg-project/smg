//! The cases of a request that names its profile, asked of a controller
//! ([`InProcess::place_asked_overriding`]): what its frame states, what
//! its host's own engine decides it by, and what a pair's decode call
//! states again.

use super::{
    super::overriding::{naming, spec, DECLINED},
    *,
};
use crate::{
    document::spec::{Bounds, Override, ProfileNames},
    service::protocol::frame_ranges::MAX_NAMED_PROFILE,
};

/// A host whose one binding lets a request name its profile. `first`, the
/// binding's own, takes the first worker of the list, and `turns` the next
/// worker in rotation.
fn allowed(workers: usize, peer: &Peer) -> Host {
    let document = spec(r#"{ "profile": "first", "override": "allowed" }"#);
    Host::of(naming(&document), workers, peer)
}

/// The host's request under the id of one byte `id`.
fn under<'a>(host: &'a Host, id: &'a str) -> PlaceRequest<'a> {
    PlaceRequest {
        request_id: Some(id),
        ..host.request()
    }
}

/// The first half for `request`, which names the profile `name`.
fn naming_ask<'h>(
    host: &'h Host,
    request: &PlaceRequest<'_>,
    name: &[u8],
) -> impl Future<Output = Asked<'h, Members>> + Send + use<'h> {
    host.engine
        .place_asked_overriding(&host.link, &host.objects, request, name, WAIT)
}

/// The frame of `request`'s ask under `name`, which is given no answer.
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

/// A frame states the profile its request names, whole, over a session of
/// protocol 3, and no name for a request that names none. The longest name
/// a frame carries is stated, and a longer one is not asked: the host's
/// engine decides that request by the name, which no profile bears. A
/// session of protocol 2 is stated no name.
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

/// Where its controller gives no answer, a host's own engine decides a
/// request by the profile it names: behind an answer that leaves the
/// request to its host, and with no session on the link. A request that
/// names none is decided by its binding's own profile, and a name the
/// binding cannot take declines the request, as the engine's own call
/// answers each.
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

/// A pair's spec under the generation `number` whose two sides are `first`
/// and whose decode is picked behind its prefill. Its binding lets a
/// request name its profile where `allowed` says so.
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

/// A pair's placement its controller's answer made keeps the name its
/// request named, and its decode call states the name again: the lease the
/// call names keeps none. The call states the name the document in force
/// at the call writes under the number the placement kept. So it states
/// the name under the document that stood, and under a next document that
/// lets a request name that profile. Under a next document whose binding
/// is locked it states none.
///
/// The binding's own profile is kept and stated as any other name. The
/// controller's document may write another profile on that binding, and a
/// call that stated no name would be decided by that one.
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

/// The stock `prefix_hash` preset with the plain ring's profile and the
/// rotation's beside its own, under a binding whose own profile is `own`
/// and that lets a request name its profile.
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

/// The frame of a request that names its profile states the one list of
/// the document that decides the request, where the document in force
/// places no routing value by its own text. Under the prefix form in
/// force, the binding's own profile named decides as that document does:
/// the frame states the heads an unnamed request's states. The plain ring
/// named states the routing value's own place, and no place for a prompt
/// that bears none. Under a rotation in force, the prefix form named
/// states the prompt's heads and the plain ring named the value's place.
///
/// Under the plain ring in force every frame states the value's own
/// place, as it did, whatever it names: a controller reads such a frame
/// by the value's word, and a prompt named to the prefix form states no
/// head there.
#[tokio::test(start_paused = true)]
async fn the_frame_of_a_request_that_names_its_profile_states_the_deciding_documents_list() {
    // A window of twenty: no ask of the case is answered.
    let mut peer = Peer::speaking(20, 3);
    peer.read_hello().await;
    let keyed = [("x-smg-routing-key", "conv-1")];
    let tokens: Vec<u32> = (0..64).collect();
    let mut asks = 0_u8;
    // The frame's places for a request that names `name`, under a
    // binding whose own profile is `own`.
    let mut places = |own: &str, headers: &dyn HeaderRead, name: &str| {
        let host = Host::of(naming(&rings_allowed(own)), 3, &peer);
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
    // The binding's own profile, named.
    assert_eq!(places(prefix, &(), prefix), heads, "its own: the heads");
    assert_eq!(places(prefix, &keyed, prefix), [2_000 + text], "its own");
    // Another document decides: its word cuts the list.
    assert!(places(prefix, &(), plain).is_empty(), "no value, no place");
    assert_eq!(places(prefix, &keyed, plain), [text], "the value's place");
    assert_eq!(places(turns, &(), prefix), heads, "the named form's heads");
    assert_eq!(places(turns, &keyed, prefix), [2_000 + text], "its head");
    assert_eq!(places(turns, &keyed, plain), [text], "the value's place");
    for name in ["", turns] {
        assert!(places(turns, &keyed, name).is_empty(), "{name}: no ring");
    }
    // The plain ring in force: the value's own place alone, as it was.
    for name in ["", plain, prefix] {
        assert_eq!(places(plain, &keyed, name), [text], "{name}: the value");
        assert!(places(plain, &(), name).is_empty(), "{name}: no value");
    }
}

/// [`rings_allowed`]'s two profiles under two bindings told apart by a
/// prompt's size. Prompts of 32 token ids or more are the first binding's,
/// whose own profile is `long`, and every other request is the second's,
/// under `short`. Both let a request name its profile.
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

/// A frame's places are asked by its request's own binding where the
/// request names its profile too, under a document whose two bindings read
/// a hash ring by two rules for one model. The case's request is short:
/// the prefix ring's binding takes it with the plain ring on the long
/// prompts, and the plain ring's binding with the prefix ring there. Under
/// the prefix ring's binding its frame states the value's place as a head,
/// named to that binding's own profile too. Named to the plain ring there,
/// it states the value's own place: the list is the deciding document's.
/// Under the plain ring's binding its frame states the value's own place,
/// named or not. Asked of the model's first profile that reads a ring, the
/// request named to the plain ring would state its head with the plain
/// ring first, and the one named to the prefix ring would state a head
/// with the prefix ring first.
#[tokio::test(start_paused = true)]
async fn a_named_requests_frame_is_asked_by_its_own_binding_under_two_ring_rules() {
    // A window of six: no ask of the case is answered.
    let mut peer = Peer::speaking(6, 3);
    peer.read_hello().await;
    let keyed = [("x-smg-routing-key", "conv-1")];
    let tokens: Vec<u32> = (0..24).collect();
    let text = "conv-1".len() as u64;
    let (prefix, plain) = ("prefix_hash", "consistent_hashing");
    let mut asks = 0_u8;
    for (long, short) in [(plain, prefix), (prefix, plain)] {
        // A gateway's catalog: it lends its ring, asks by the placing
        // calls, which key by the request's binding, and names profiles.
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
        // The frame's places for the short request that names `name`. Each
        // ask goes under an id of its own: an earlier one's stays taken.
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

/// A host's engine whose document states a pair by two bindings told apart
/// by a prompt's size and picks a pair's decode behind its prefill. Its
/// host keys a request by the request's own binding and hands the engine
/// the profile a request names. `ring` is the plain hash ring and `turns`
/// the rotation. A prompt of eight token ids or more pairs under the first
/// binding, which runs `own` on both sides and lets a request name its
/// profile. Every other request pairs under the locked second binding.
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

/// A pair that names its profile states its later decode by the document
/// that decides it: the one its host holds for the name, as its controller
/// decides the frame under the one it holds for that name. Under a binding
/// whose own profile takes turns, a pair that names the plain hash ring
/// names its decode: its frame states the number and no later decode,
/// though neither side of the binding's own profile reads the number. Under
/// a binding whose own profile is that ring, a pair that names the rotation
/// names no worker, and its frame keeps its later decode. A frame that
/// names no profile, or its binding's own, goes by the binding's own
/// profile each way.
///
/// A session of protocol 2 reads no name: the frame states none, and goes
/// by the binding's own profile, which decides it at its controller.
#[tokio::test(start_paused = true)]
async fn a_pair_that_names_its_profile_states_its_later_decode_by_that_profile() {
    let headers = [(target::TARGET, "1")];
    let tokens = [7_u32; 8];
    let mut asks = 0_u8;
    let mut said = Vec::new();
    for (own, other) in [("turns", "ring"), ("ring", "turns")] {
        // A window of three: no ask of the case is answered.
        let mut peer = Peer::speaking(3, 3);
        peer.read_hello().await;
        let pair = PairHost::of(named_by_size(own), 2, 0, &peer).paired_with_all();
        for name in [other, "", own] {
            // Each ask under an id of its own: an earlier one's stays taken.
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

/// An `epd` spec whose view names the hash ring's target source, in the
/// engine of a host that hands the engine the profile a request names.
/// `ring` is the plain hash ring and `turns` the rotation. The one binding
/// runs `own` on both sides of its pair and lets a request name its
/// profile. Its encoders take turns.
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

/// An encode request with items that names its profile is read for the
/// number it carries by the document that decides it: the one its host
/// holds for the name, as its controller decides its frame under the one
/// it holds for that name. A request that names its worker stays with its
/// host. Under a binding whose own sides take turns, a request that names
/// the plain hash ring names its worker and is not asked: its host's
/// engine holds its pair to that worker, by the name. Under a binding
/// whose own sides are that ring, a request that names the rotation
/// carries its number for nothing here: it is asked, and its frame states
/// its items, the name and the number as the request carries it. A
/// controller that decides the frame under another document, one whose
/// binding takes no name, holds the pair to that number by its own sides.
/// A request that names no profile, or its binding's own, goes by the
/// binding's own sides each way.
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
        // A window of three: no ask of the case is answered. A session of
        // protocol 3 reads the name a frame states.
        let mut peer = Peer::speaking(3, 3);
        peer.read_hello().await;
        let pair = PairHost::of(named_three(own), 2, 2, &peer);
        let lists = pair.lists(&Open);
        let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS; 2], &[1, 1]);
        for name in [other, "", own] {
            // Each ask under an id of its own: an earlier one's stays taken.
            asks += 1;
            let id = char::from(asks).to_string();
            let request = PlaceRequest {
                request_id: Some(&id),
                headers: &headers,
                encode: Some(items),
                ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
            };
            let ask = naming_ask(&pair.host, &request, name.as_bytes());
            // What the request's frame states: its number, and whether it
            // holds the items. None for a request that is not asked.
            let frame = match poll(pin!(ask)) {
                Poll::Ready(asked) => {
                    let unsent = poll(pin!(peer.requests.next())).is_pending();
                    assert!(unsent, "{own}, {name}: no frame went out");
                    assert!(asked.unavailable().is_none(), "the call's own rule");
                    // The host's engine decides it, by the name.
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
