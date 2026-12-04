//! The cases of a request that names its profile, asked of a controller
//! ([`InProcess::place_asked_overriding`]): what its frame states, what
//! its host's own engine decides it by, and what a pair's decode call
//! states again.

use super::{
    super::overriding::{naming, spec, DECLINED},
    *,
};
use crate::service::protocol::frame_ranges::MAX_NAMED_PROFILE;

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
