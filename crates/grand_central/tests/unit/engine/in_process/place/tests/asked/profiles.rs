//! The cases of a request that names its profile, asked of a controller
//! ([`InProcess::place_asked_overriding`]): what its frame states, what
//! its host's own engine decides it by, and what a pair's decode call
//! states again.

use super::{
    super::overriding::{naming, spec, DECLINED},
    *,
};
use crate::{
    document::spec::{Bounds, Override},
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
                "profiles": {{ "prefill": "first", "decode": "first" }}{word}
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

/// The stock `prefix_hash` preset with the plain ring's profile beside its
/// own, under a binding whose own profile is `own` and that lets a request
/// name its profile.
fn rings_allowed(own: &str) -> PolicySpec {
    let mut document = PolicySpec::preset("prefix_hash").expect("a built-in preset");
    document.generation = 1;
    let plain = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    document.profiles.extend(plain.profiles);
    let binding = &mut document.bindings[0];
    binding.profile = Some(own.to_owned());
    binding.profile_override = Override::Allowed;
    document
}

/// The frame of a request that names its profile states no place of its
/// prompt's heads. Its host cuts the heads by the word of the document in
/// force, and the request is decided under the named profile's document,
/// whose word may be another: a controller would walk its ring from places
/// that profile does not read. So it is for the binding's own profile
/// named too. A routing value's own place is stated as it was, under a
/// document in force that places by that text. A request that names no
/// profile is stated its heads' places.
#[tokio::test(start_paused = true)]
async fn the_frame_of_a_request_that_names_its_profile_states_no_heads_place() {
    // A window of nine: no ask of the case is answered.
    let mut peer = Peer::speaking(9, 3);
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
    let (prefix, plain) = ("prefix_hash", "consistent_hashing");
    assert!(!places(prefix, &(), "").is_empty(), "the prompt's heads");
    assert_eq!(places(prefix, &keyed, ""), [2_000 + text], "the key's head");
    for name in [plain, prefix] {
        assert!(places(prefix, &(), name).is_empty(), "{name}: no head");
        assert!(places(prefix, &keyed, name).is_empty(), "{name}: no head");
    }
    for name in ["", plain, prefix] {
        assert_eq!(places(plain, &keyed, name), [text], "{name}: the value");
    }
}

/// [`rings_allowed`]'s two profiles under two bindings told apart by a
/// prompt's size. Prompts of 32 token ids or more are the first binding's,
/// whose own profile is `long`, and every other request is the second's,
/// under `short`. Both let a request name its profile.
fn two_rings_allowed(long: &str, short: &str) -> PolicySpec {
    let mut document = rings_allowed(short);
    let mut first = document.bindings[0].clone();
    first.profile = Some(long.to_owned());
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
/// and none where it names a profile: its heads are cut by the document in
/// force. Under the plain ring's binding its frame states the value's own
/// place, named or not. Asked of the model's first profile that reads a
/// ring, the named request's head would cross as a value's place with the
/// plain ring first, and its value's place would be dropped with the
/// prefix ring first.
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
            assert_eq!(places(""), [2_000 + text], "{long}: the key's head");
            for name in [plain, prefix] {
                assert!(places(name).is_empty(), "{long}: {name}: no head");
            }
        } else {
            for name in ["", plain, prefix] {
                assert_eq!(places(name), [text], "{long}: {name}: the value");
            }
        }
    }
}
