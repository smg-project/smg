//! The cases of a frame whose request names its profile
//! (`DecideRequest.named_profile`), under a spec a stock controller takes:
//! the catalog a controller serves says that it hands the engine the name.

use super::{encode::served_encode, *};
use crate::{
    engine::decision::PROFILE_OVERRIDE,
    service::controller::{
        decision_slots::tests::encode::{frame_of, member_of, ENCODED, PUSHING},
        Controller,
    },
};

/// A spec of two profiles under the generation `number`, its one binding
/// written as `binding` says, as a controller's store applies it. `first`
/// takes the first worker its filters keep, and `turns` the next worker in
/// rotation.
fn served_spec(binding: &str, number: u64) -> AppliedSpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":{number},
            "profiles":{{
              "first":{{"filter":["healthy"],"pick":"passthrough"}},
              "turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "bindings":[{binding}]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
    staged(
        &document,
        &Controller::served_catalog(StageRegistry::builtin()),
    )
}

/// The frame of [`MODEL`] under `id` whose request names `name`.
fn naming(id: u8, name: &[u8]) -> proto::DecideRequest {
    proto::DecideRequest {
        named_profile: name.to_vec(),
        ..frame_for(MODEL, id, u64::from(id))
    }
}

/// A stock controller takes a spec whose binding says `override: allowed`,
/// and decides a frame by the profile its request names: the rotation's
/// turns over the fleet's three single workers, where the binding's own
/// profile takes one worker each time. A frame that names none, or the
/// binding's own profile, is decided by that profile. A name the binding
/// cannot take declines the frame under the engine's name for it. Under a
/// next spec whose binding is locked, a name is ignored.
#[test]
fn a_frame_is_decided_by_the_profile_its_request_names() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    fleet(&store, &objects);
    let allowed = served_spec(r#"{"profile":"first","override":"allowed"}"#, 1);
    store.apply(allowed).expect("above the unbound start");
    let now = Instant::now();
    let decided = |id: u8, name: &[u8]| {
        let frame = naming(id, name);
        served(&store, &objects, frame, GATEWAY, (now, now), None)
    };
    let (mut turned, mut own) = (BTreeSet::new(), BTreeSet::new());
    for id in 1..=8 {
        turned.extend(first(&decided(id, b"turns")));
        own.extend(first(&decided(id, b"")));
        own.extend(first(&decided(id, b"first")));
    }
    assert_eq!(turned.len(), 3, "the named profile takes turns");
    assert_eq!(own.len(), 1, "the binding's own profile takes one worker");
    let cannot: [&[u8]; 3] = [b"nobody", b"Turns", &[0xff]];
    for name in cannot {
        let declined = Some((ShedReason::PolicyDeclined, PROFILE_OVERRIDE));
        assert_eq!(shed_of(&decided(9, name)), declined, "{name:?}");
    }

    let locked = served_spec(r#"{"profile":"first"}"#, 2);
    store.apply(locked).expect("the next generation");
    let mut ignored = BTreeSet::new();
    for id in 10..=17 {
        ignored.extend(first(&decided(id, b"turns")));
        ignored.extend(first(&decided(id, b"nobody")));
    }
    assert_eq!(ignored.len(), 1, "a locked binding's own profile decides");
}

/// The spec of [`served_spec`]'s two profiles under one pair binding that
/// runs `own` on both sides and lets a request name its profile, as a
/// controller's store applies it.
fn served_pair_spec(own: &str) -> AppliedSpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{
              "first":{{"filter":["healthy"],"pick":"passthrough"}},
              "turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "bindings":[
              {{"match":{{"phase":["prefill","decode"]}},"plan":"pd-pair",
               "profiles":{{"prefill":"{own}","decode":"{own}"}},"override":"allowed"}},
              {{"profile":"first"}}]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
    staged(
        &document,
        &Controller::served_catalog(StageRegistry::builtin()),
    )
}

/// A pair's two frames are decided by the profile their request names: its
/// first frame, and the decode call that states the name again.
///
/// The controller's binding runs `turns` on both sides, and the gateway's
/// runs `first`. A gateway states its binding's own profile as any other
/// name, on both frames, so both are decided by `first`: one decode each
/// time. A frame that states no name, or the controller's own, is decided
/// by `turns` over the fleet's three. So a decode call that stated none
/// would be decided by another profile than its pair's first frame.
///
/// A name the binding cannot take declines either frame under the engine's
/// name for it.
#[test]
fn a_pairs_frames_are_decided_by_the_profile_their_request_names() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(served_pair_spec("turns"))
        .expect("above the unbound start");
    let prefill = side_member(&store, &objects, "p0", Role::Prefill, None);
    for n in 0..3 {
        side_member(&store, &objects, &format!("d{n}"), Role::Decode, None);
    }
    let now = Instant::now();
    let unread = Arc::new(LoadSnapshot::default());
    let pair = |n: u8, name: &[u8]| {
        let frame = proto::DecideRequest {
            named_profile: name.to_vec(),
            ..at_prefill(n, WireModes::NONE, None)
        };
        served_pair(&store, &objects, frame, GATEWAY, now)
    };
    // The decode call behind the pair's prefill, which was sent.
    let call = |n: u8, name: &[u8]| {
        let frame = proto::DecideRequest {
            named_profile: name.to_vec(),
            ..at_call(n, LeaseId(1), WireModes::NONE, None)
        };
        let (asked, given) = ((GATEWAY, now), (&unread, None));
        served_call(&store, &objects, frame, asked, (prefill, None), given)
    };
    let decode = |decision: &Decision| pairs_of(decision).first().map(|&(_, decode)| decode);
    let (mut named, mut own) = (BTreeSet::new(), BTreeSet::new());
    let (mut called, mut called_own) = (BTreeSet::new(), BTreeSet::new());
    for n in 1..=8 {
        named.extend(decode(&pair(n, b"first")));
        own.extend(decode(&pair(n, b"")));
        own.extend(decode(&pair(n, b"turns")));
        called.extend(decode(&call(n, b"first")));
        called_own.extend(decode(&call(n, b"")));
        called_own.extend(decode(&call(n, b"turns")));
    }
    assert_eq!(named.len(), 1, "a pair's decode under the named profile");
    assert_eq!(own.len(), 3, "a pair's decodes under the binding's own");
    assert_eq!(called.len(), 1, "a call's decode under the named profile");
    assert_eq!(
        called_own.len(),
        3,
        "a call's decodes under the binding's own"
    );
    let declined = Some((ShedReason::PolicyDeclined, PROFILE_OVERRIDE));
    assert_eq!(
        shed_of(&pair(9, b"nobody")),
        declined,
        "a pair's first frame"
    );
    assert_eq!(shed_of(&call(9, b"nobody")), declined, "a decode call");
}

/// The spec of [`served_spec`]'s two profiles under two bindings of every
/// model. The first asks a fact of the request, the header `x-tier` with
/// the value `gold`, and lets a request name its profile. The second takes
/// the rest and is locked.
fn served_matching_spec() -> AppliedSpec {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-tier"]},
        "profiles":{
          "first":{"filter":["healthy"],"pick":"passthrough"},
          "turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","header":{"name":"x-tier","values":["gold"]}},
           "profile":"first","override":"allowed"},
          {"match":{"model":"*"},"profile":"first"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    staged(
        &document,
        &Controller::served_catalog(StageRegistry::builtin()),
    )
}

/// No one binding answers for a model whose first binding asks a fact of
/// the request: the binding of a frame that names a profile is found by
/// the request the frame makes. A frame that carries the header the first
/// binding asks is decided by the profile it names, and declined under a
/// name that binding cannot take. A frame that carries another value, or
/// no such header, falls to the locked binding, which ignores its name.
#[test]
fn a_named_frames_binding_is_found_by_the_fact_its_match_reads() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    fleet(&store, &objects);
    store
        .apply(served_matching_spec())
        .expect("above the unbound start");
    let now = Instant::now();
    // A frame names a header by its place in the view: `x-tier` is at 0.
    let decided = |id: u8, headers: &[(u32, &str)], profile: &[u8]| {
        let mut frame = naming(id, profile);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.headers = headers
            .iter()
            .map(|&(place, value)| proto::Header {
                name: place,
                value: value.to_owned(),
            })
            .collect();
        served(&store, &objects, frame, GATEWAY, (now, now), None)
    };
    let (mut turned, mut rest) = (BTreeSet::new(), BTreeSet::new());
    for id in 1..=8 {
        turned.extend(first(&decided(id, &[(0, "gold")], b"turns")));
        rest.extend(first(&decided(id, &[], b"turns")));
        rest.extend(first(&decided(id, &[(0, "bronze")], b"nobody")));
    }
    assert_eq!(turned.len(), 3, "the name decides under the binding found");
    assert_eq!(rest.len(), 1, "the locked binding ignores a name");
    let declined = Some((ShedReason::PolicyDeclined, PROFILE_OVERRIDE));
    assert_eq!(shed_of(&decided(9, &[(0, "gold")], b"nobody")), declined);
}

/// The spec of [`served_spec`]'s two profiles under two pair bindings told
/// apart by a prompt's size. The first takes a prompt of 1,024 tokens and
/// more and lets a request name its profile. The second takes the rest and
/// is locked. Both run `turns` on both sides.
fn served_matching_pair_spec() -> AppliedSpec {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{
          "first":{"filter":["healthy"],"pick":"passthrough"},
          "turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"phase":["prefill","decode"],"prompt_tokens":{"min":1024}},
           "plan":"pd-pair","profiles":{"prefill":"turns","decode":"turns"},
           "override":"allowed"},
          {"match":{"phase":["prefill","decode"]},"plan":"pd-pair",
           "profiles":{"prefill":"turns","decode":"turns"}},
          {"profile":"first"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    staged(
        &document,
        &Controller::served_catalog(StageRegistry::builtin()),
    )
}

/// A pair's binding beside a match on the request is found by the facts
/// its frames state, for a frame that names a profile too: the pair's
/// first frame, and the decode call that states the size and the name
/// again. A long prompt is the first binding's: a frame that names `first`
/// is decided by it on both frames, one decode each time, and a frame that
/// names none by the binding's own `turns`, over the three decodes. A name
/// that binding cannot take declines either frame. A short prompt is the
/// locked binding's, which ignores a name on both frames.
#[test]
fn a_named_pairs_binding_is_found_by_the_fact_its_match_reads() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(served_matching_pair_spec())
        .expect("above the unbound start");
    let prefill = side_member(&store, &objects, "p0", Role::Prefill, None);
    for n in 0..3 {
        side_member(&store, &objects, &format!("d{n}"), Role::Decode, None);
    }
    let now = Instant::now();
    let unread = Arc::new(LoadSnapshot::default());
    // A frame that states its prompt's size and the name of a profile.
    let stating = |mut frame: proto::DecideRequest, tokens: u32, name: &[u8]| {
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.prompt_tokens = tokens;
        frame.named_profile = name.to_vec();
        frame
    };
    // The decode a pair's first frame is given.
    let pair = |n: u8, tokens: u32, name: &[u8]| {
        let frame = stating(at_prefill(n, WireModes::NONE, None), tokens, name);
        served_pair(&store, &objects, frame, GATEWAY, now)
    };
    // The decode of the call behind the pair's prefill, which was sent.
    let call = |n: u8, tokens: u32, name: &[u8]| {
        let lease = at_call(n, LeaseId(1), WireModes::NONE, None);
        let frame = stating(lease, tokens, name);
        let (asked, given) = ((GATEWAY, now), (&unread, None));
        served_call(&store, &objects, frame, asked, (prefill, None), given)
    };
    let decode = |decision: &Decision| pairs_of(decision).first().map(|&(_, decode)| decode);
    let (mut named, mut own, mut locked) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    let (mut called, mut called_own, mut called_locked) =
        (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    for n in 1..=8 {
        named.extend(decode(&pair(n, 1024, b"first")));
        own.extend(decode(&pair(n, 1024, b"")));
        locked.extend(decode(&pair(n, 1023, b"first")));
        called.extend(decode(&call(n, 1024, b"first")));
        called_own.extend(decode(&call(n, 1024, b"")));
        called_locked.extend(decode(&call(n, 1023, b"first")));
    }
    assert_eq!(named.len(), 1, "a long pair under the named profile");
    assert_eq!(own.len(), 3, "a long pair under the binding's own");
    assert_eq!(locked.len(), 3, "a short pair's name is ignored");
    assert_eq!(called.len(), 1, "a long call under the named profile");
    assert_eq!(called_own.len(), 3, "a long call under the binding's own");
    assert_eq!(called_locked.len(), 3, "a short call's name is ignored");
    let declined = Some((ShedReason::PolicyDeclined, PROFILE_OVERRIDE));
    assert_eq!(shed_of(&pair(9, 1024, b"nobody")), declined, "a long pair");
    assert_eq!(shed_of(&call(9, 1024, b"nobody")), declined, "a long call");
    assert_eq!(shed_of(&pair(9, 1023, b"nobody")), None, "a short pair");
    assert_eq!(shed_of(&call(9, 1023, b"nobody")), None, "a short call");
}

/// The spec of [`served_spec`]'s two profiles under two `epd` bindings told
/// apart by a prompt's size, with a decode profile each. The first takes a
/// prompt of 1,024 tokens and more, runs `turns` on its pair's two sides
/// and lets a request name its profile. The second takes the rest, runs
/// `first` on both sides and is locked. Each item's encoder goes by
/// `first` under both.
fn served_matching_encode_spec() -> AppliedSpec {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{
          "first":{"filter":["healthy"],"pick":"passthrough"},
          "turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"prompt_tokens":{"min":1024}},"plan":"epd",
           "profiles":{"encode":"first","prefill":"turns","decode":"turns"},
           "override":"allowed"},
          {"plan":"epd",
           "profiles":{"encode":"first","prefill":"first","decode":"first"}}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    staged(
        &document,
        &Controller::served_catalog(StageRegistry::builtin()),
    )
}

/// An encode request's binding beside a match on the request is found by
/// the facts its frames state: the frame that carries its items, and the
/// decode call that states the size and the name again. Each frame runs
/// the decode profile of the binding it finds. A long prompt is the first
/// binding's: a frame that names none is decided by the binding's own
/// `turns`, over the three decodes, and one that names `first` by it, one
/// decode each time. A name that binding cannot take declines either
/// frame. A short prompt is the locked binding's: its decode goes by that
/// binding's `first` on both frames, and a name is ignored.
#[test]
fn a_named_encode_requests_binding_is_found_by_the_fact_its_match_reads() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(served_matching_encode_spec())
        .expect("above the unbound start");
    let member = |name: &str, role| member_of(&store, &objects, ENCODED, name, role, PUSHING);
    let prefill = member("p0", Role::Prefill);
    member("e0", Role::Encode);
    for n in 0..3 {
        member(&format!("d{n}"), Role::Decode);
    }
    let now = Instant::now();
    let unread = Arc::new(LoadSnapshot::default());
    // A frame that states its prompt's size and the name of a profile.
    let stating = |mut frame: proto::DecideRequest, tokens: u32, name: &[u8]| {
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.prompt_tokens = tokens;
        frame.named_profile = name.to_vec();
        frame
    };
    // The decode an encode request's frame is given, beside its item's
    // encoder.
    let pair = |n: u8, tokens: u32, name: &[u8]| {
        let frame = frame_of(ENCODED, n, 1, WireModes::NONE, None);
        served_encode(&store, &objects, stating(frame, tokens, name), GATEWAY, now).0
    };
    // The decode of the call behind the pair's prefill, which was sent. The
    // call's frame is the request's own, less its item.
    let call = |n: u8, tokens: u32, name: &[u8]| {
        let mut frame = frame_of(ENCODED, n, 1, WireModes::NONE, None);
        frame.encode = None;
        frame.decode_of = Some(1);
        let (asked, given) = ((GATEWAY, now), (&unread, None));
        let frame = stating(frame, tokens, name);
        served_call(&store, &objects, frame, asked, (prefill, None), given)
    };
    let decode = |decision: &Decision| pairs_of(decision).first().map(|&(_, decode)| decode);
    let (mut named, mut own, mut locked) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    let (mut called, mut called_own, mut called_locked) =
        (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    for n in 1..=8 {
        named.extend(decode(&pair(n, 1024, b"first")));
        own.extend(decode(&pair(n, 1024, b"")));
        locked.extend(decode(&pair(n, 1023, b"turns")));
        called.extend(decode(&call(n, 1024, b"first")));
        called_own.extend(decode(&call(n, 1024, b"")));
        called_locked.extend(decode(&call(n, 1023, b"turns")));
    }
    assert_eq!(named.len(), 1, "a long request under the named profile");
    assert_eq!(own.len(), 3, "a long request under its binding's own");
    assert_eq!(locked.len(), 1, "a short request under its binding's own");
    assert_eq!(called.len(), 1, "a long call under the named profile");
    assert_eq!(called_own.len(), 3, "a long call under its binding's own");
    assert_eq!(
        called_locked.len(),
        1,
        "a short call under its binding's own"
    );
    let declined = Some((ShedReason::PolicyDeclined, PROFILE_OVERRIDE));
    assert_eq!(
        shed_of(&pair(9, 1024, b"nobody")),
        declined,
        "a long request"
    );
    assert_eq!(shed_of(&call(9, 1024, b"nobody")), declined, "a long call");
    assert_eq!(shed_of(&pair(9, 1023, b"nobody")), None, "a short request");
    assert_eq!(shed_of(&call(9, 1023, b"nobody")), None, "a short call");
}

/// A stock controller takes a spec that matches by a prompt's size and
/// holds one profile whose hash ring places by the routing key. A long
/// frame is the ring's: every frame of one key goes to one worker, the
/// worker that key takes under the ring's profile alone, and the keys have
/// more than one owner. A short frame is the other binding's: its key
/// places nothing, and its requests take the fleet's turns.
#[test]
fn a_ring_by_the_routing_key_decides_a_matched_frame_by_its_key() {
    let spec = |bindings: &str| {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{{
                  "ring":{{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"}},
                  "turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
                "bindings":[{bindings}]}}"#
        );
        let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
        staged(
            &document,
            &Controller::served_catalog(StageRegistry::builtin()),
        )
    };
    let fleet_under = |bindings: &str| {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        fleet(&store, &objects);
        store
            .apply(spec(bindings))
            .expect("above the unbound start");
        (store, objects)
    };
    let matched = fleet_under(
        r#"{"match":{"prompt_tokens":{"min":1024}},"profile":"ring"},{"profile":"turns"}"#,
    );
    let alone = fleet_under(r#"{"profile":"ring"}"#);
    let now = Instant::now();
    type Fleet = (Arc<MemoryStore>, Arc<Objects<Members>>);
    let decided = |(store, objects): &Fleet, id: u8, key: u64, tokens: u32| {
        let mut frame = keyed(frame_for(MODEL, id, u64::from(id)), key);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.prompt_tokens = tokens;
        first(&served(store, objects, frame, GATEWAY, (now, now), None))
    };
    let mut owners = BTreeSet::new();
    for key in 1..=8_u64 {
        let id = u8::try_from(key).expect("a small key");
        let owner = decided(&matched, id, key, 4_096);
        assert!(owner.is_some(), "key {key}");
        for turn in 1..=3 {
            assert_eq!(
                decided(&matched, id + 16 * turn, key, 4_096),
                owner,
                "key {key}"
            );
        }
        assert_eq!(
            decided(&alone, id, key, 4_096),
            owner,
            "key {key}: as alone"
        );
        owners.insert(owner);
    }
    assert!(owners.len() > 1, "the keys have more than one owner");
    let mut turned = BTreeSet::new();
    for id in 100..=107 {
        turned.extend(decided(&matched, id, 1, 8));
    }
    assert_eq!(turned.len(), 3, "a short frame's key places nothing");
}

/// A stock controller takes the profile whose hash ring places by the
/// routing key on a pair's side, beside a match on the request. A long
/// prompt's pair is the first binding's, whose decode side names that
/// profile: every pair of one key takes one decode, and the keys have more
/// than one. A short prompt's pair is the other binding's: its key places
/// nothing, and its decodes take the turns.
#[test]
fn a_ring_on_a_pairs_decode_side_decides_a_matched_pairs_decode_by_its_key() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{
          "first":{"filter":["healthy"],"pick":"passthrough"},
          "ring":{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"},
          "turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"phase":["prefill","decode"],"prompt_tokens":{"min":1024}},
           "plan":"pd-pair","profiles":{"prefill":"turns","decode":"ring"}},
          {"match":{"phase":["prefill","decode"]},"plan":"pd-pair",
           "profiles":{"prefill":"turns","decode":"turns"}},
          {"profile":"first"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store
        .apply(staged(&document, &catalog))
        .expect("above the unbound start");
    side_member(&store, &objects, "p0", Role::Prefill, None);
    for n in 0..3 {
        side_member(&store, &objects, &format!("d{n}"), Role::Decode, None);
    }
    let now = Instant::now();
    // The decode of a pair whose first frame states a key and its prompt's
    // size.
    let decode = |n: u8, key: u64, tokens: u32| {
        let mut frame = keyed(at_prefill(n, WireModes::NONE, None), key);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.prompt_tokens = tokens;
        let decision = served_pair(&store, &objects, frame, GATEWAY, now);
        pairs_of(&decision).first().map(|&(_, decode)| decode)
    };
    let mut owners = BTreeSet::new();
    for key in 1..=8_u64 {
        let id = u8::try_from(key).expect("a small key");
        let owner = decode(id, key, 4_096);
        assert!(owner.is_some(), "key {key}");
        for turn in 1..=3 {
            assert_eq!(decode(id + 16 * turn, key, 4_096), owner, "key {key}");
        }
        owners.insert(owner);
    }
    assert!(owners.len() > 1, "the keys have more than one owner");
    let mut turned = BTreeSet::new();
    for id in 100..=107 {
        turned.extend(decode(id, 1, 8));
    }
    assert_eq!(turned.len(), 3, "a short pair's key places nothing");
}

/// A stock controller takes a spec that matches by a prompt's size and
/// holds two profiles whose hash rings place by the routing key, for one
/// model's requests: one rule, the key's own text. A long frame is the
/// first profile's and a short frame the second's. Every frame of one key
/// goes to one worker whichever binding takes it, the worker that key
/// takes under the first profile alone, and the keys have more than one
/// owner.
#[test]
fn two_rings_by_the_routing_key_decide_a_matched_models_frames_alike() {
    let spec = |bindings: &str| {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{{
                  "ring":{{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"}},
                  "zone":{{"score":["consistent-hash"],"pick":"best"}}}},
                "bindings":[{bindings}]}}"#
        );
        let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
        staged(
            &document,
            &Controller::served_catalog(StageRegistry::builtin()),
        )
    };
    let fleet_under = |bindings: &str| {
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        fleet(&store, &objects);
        store
            .apply(spec(bindings))
            .expect("above the unbound start");
        (store, objects)
    };
    let matched = fleet_under(
        r#"{"match":{"prompt_tokens":{"min":1024}},"profile":"ring"},{"profile":"zone"}"#,
    );
    let alone = fleet_under(r#"{"profile":"ring"}"#);
    let now = Instant::now();
    type Fleet = (Arc<MemoryStore>, Arc<Objects<Members>>);
    // Where the `id`th frame of `key` and `tokens` is sent, with `place`
    // stated as where its key stands on its gateway's ring.
    let placed = |(store, objects): &Fleet, id: u8, key: u64, tokens: u32, place: Option<u64>| {
        let mut frame = keyed(frame_for(MODEL, id, u64::from(id)), key);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.prompt_tokens = tokens;
        facts.ring_positions = place.into_iter().collect();
        first(&served(store, objects, frame, GATEWAY, (now, now), None))
    };
    let decided =
        |fleet: &Fleet, id: u8, key: u64, tokens: u32| placed(fleet, id, key, tokens, None);
    let mut owners = BTreeSet::new();
    for key in 1..=8_u64 {
        let id = u8::try_from(key).expect("a small key");
        let owner = decided(&alone, id, key, 4_096);
        assert!(owner.is_some(), "key {key}");
        // A long frame is `ring`'s and a short one `zone`'s: one owner.
        assert_eq!(decided(&matched, id, key, 4_096), owner, "key {key}: long");
        assert_eq!(
            decided(&matched, id + 16, key, 8),
            owner,
            "key {key}: short"
        );
        owners.insert(owner);
    }
    assert!(owners.len() > 1, "the keys have more than one owner");
    // A frame that states where its key stands on its gateway's ring is
    // sent by that place and not by its key, under either profile as
    // under the first alone: two places the wire contract records, under
    // one key, go to two workers.
    let places = [
        (40_u8, 0xf73b_ad05_1bc2_1359_u64),
        (50, 0xdda2_2bac_6f8c_d08f),
    ];
    let stated = places.map(|(n, place)| {
        let place = Some(place);
        let owner = placed(&alone, n, 17, 4_096, place);
        assert_eq!(placed(&matched, n + 1, 17, 4_096, place), owner, "long");
        assert_eq!(placed(&matched, n + 2, 17, 8, place), owner, "short");
        owner
    });
    assert!(
        stated[0].is_some() && stated[0] != stated[1],
        "two places, two workers"
    );
}
