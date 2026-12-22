use super::{encode::served_encode, *};
use crate::{
    engine::decision::PROFILE_OVERRIDE,
    service::controller::{
        decision_slots::tests::encode::{frame_of, member_of, ENCODED, PUSHING},
        Controller,
    },
};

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

fn naming(id: u8, name: &[u8]) -> proto::DecideRequest {
    proto::DecideRequest {
        named_profile: name.to_vec(),
        ..frame_for(MODEL, id, u64::from(id))
    }
}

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

fn served_pair_spec(own: &str) -> AppliedSpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{
              "first":{{"filter":["healthy"],"pick":"passthrough"}},
              "turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "bindings":[
              {{"plan":"pd-pair",
               "profile":{{"prefill":"{own}","decode":"{own}"}},"override":"allowed"}},
              {{"profile":"first"}}]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
    staged(
        &document,
        &Controller::served_catalog(StageRegistry::builtin()),
    )
}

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

#[test]
fn a_named_frames_binding_is_found_by_the_fact_its_match_reads() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    fleet(&store, &objects);
    store
        .apply(served_matching_spec())
        .expect("above the unbound start");
    let now = Instant::now();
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

fn served_matching_pair_spec() -> AppliedSpec {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{
          "first":{"filter":["healthy"],"pick":"passthrough"},
          "turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"prompt_tokens":{"min":1024}},
           "plan":"pd-pair","profile":{"prefill":"turns","decode":"turns"},
           "override":"allowed"},
          {"plan":"pd-pair",
           "profile":{"prefill":"turns","decode":"turns"}},
          {"profile":"first"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    staged(
        &document,
        &Controller::served_catalog(StageRegistry::builtin()),
    )
}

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
    let stating = |mut frame: proto::DecideRequest, tokens: u32, name: &[u8]| {
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.prompt_tokens = tokens;
        frame.named_profile = name.to_vec();
        frame
    };
    let pair = |n: u8, tokens: u32, name: &[u8]| {
        let frame = stating(at_prefill(n, WireModes::NONE, None), tokens, name);
        served_pair(&store, &objects, frame, GATEWAY, now)
    };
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

fn served_matching_encode_spec() -> AppliedSpec {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{
          "first":{"filter":["healthy"],"pick":"passthrough"},
          "turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"prompt_tokens":{"min":1024}},"plan":"epd",
           "profile":{"encode":"first","prefill":"turns","decode":"turns"},
           "override":"allowed"},
          {"plan":"epd",
           "profile":{"encode":"first","prefill":"first","decode":"first"}}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    staged(
        &document,
        &Controller::served_catalog(StageRegistry::builtin()),
    )
}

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
    let stating = |mut frame: proto::DecideRequest, tokens: u32, name: &[u8]| {
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.prompt_tokens = tokens;
        frame.named_profile = name.to_vec();
        frame
    };
    let pair = |n: u8, tokens: u32, name: &[u8]| {
        let frame = frame_of(ENCODED, n, 1, WireModes::NONE, None);
        served_encode(&store, &objects, stating(frame, tokens, name), GATEWAY, now).0
    };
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

#[test]
fn a_ring_on_a_pairs_decode_side_decides_a_matched_pairs_decode_by_its_key() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{
          "first":{"filter":["healthy"],"pick":"passthrough"},
          "ring":{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"},
          "turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"prompt_tokens":{"min":1024}},
           "plan":"pd-pair","profile":{"prefill":"turns","decode":"ring"}},
          {"plan":"pd-pair",
           "profile":{"prefill":"turns","decode":"turns"}},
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
        assert_eq!(decided(&matched, id, key, 4_096), owner, "key {key}: long");
        assert_eq!(
            decided(&matched, id + 16, key, 8),
            owner,
            "key {key}: short"
        );
        owners.insert(owner);
    }
    assert!(owners.len() > 1, "the keys have more than one owner");
    // Use two positions from the wire contract that reach different workers with the same key.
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

#[test]
fn two_ring_rules_decide_a_matched_models_frames_each_by_its_own() {
    let spec = |bindings: &str| {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{{
                  "near":{{"score":[{{"consistent-hash":{{"prefix_tokens":32}}}}],
                          "pick":"best"}},
                  "ring":{{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"}}}},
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
    let by_key = fleet_under(r#"{"profile":"ring"}"#);
    let by_heads = fleet_under(r#"{"profile":"near"}"#);
    let now = Instant::now();
    type Fleet = (Arc<MemoryStore>, Arc<Objects<Members>>);
    let placed = |fleet: &Fleet, id: u8, key: u64, tokens: u32, place: Option<u64>| {
        let (store, objects) = fleet;
        let mut frame = keyed(frame_for(MODEL, id, u64::from(id)), key);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.prompt_tokens = tokens;
        facts.ring_positions = place.into_iter().collect();
        first(&served(store, objects, frame, GATEWAY, (now, now), None))
    };
    let unkeyed = |fleet: &Fleet, id: u8, lead: u64| {
        let (store, objects) = fleet;
        let mut frame = frame_for(MODEL, id, u64::from(id));
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.prompt_tokens = 8 * 16;
        facts.block_hashes = (lead..lead + 8).collect();
        facts.hash_kind = proto::HashKind::Token.into();
        first(&served(store, objects, frame, GATEWAY, (now, now), None))
    };
    let places = [
        (10_u8, 0xf73b_ad05_1bc2_1359_u64),
        (20, 0xdda2_2bac_6f8c_d08f),
    ];
    let alone = |fleet: &Fleet| -> Vec<_> {
        let owner = |key: u8| placed(fleet, key, u64::from(key), 8, None);
        (1..=8_u8).map(owner).collect()
    };
    let (ringed, headed) = (alone(&by_key), alone(&by_heads));
    for owners in [&ringed, &headed] {
        assert!(owners.iter().all(Option::is_some), "{owners:?}");
        let distinct: BTreeSet<_> = owners.iter().collect();
        assert!(distinct.len() > 1, "eight keys on one worker: {owners:?}");
    }
    let stated = places.map(|(n, place)| placed(&by_key, 100 + n, 17, 8, Some(place)));
    assert!(
        stated[0].is_some() && stated[0] != stated[1],
        "two places, two workers"
    );
    let headed_at = places.map(|(n, place)| placed(&by_heads, 120 + n, 17, 8, Some(place)));
    assert!(
        headed_at[0].is_some() && headed_at[0] != headed_at[1],
        "two heads' places, two workers"
    );
    // Swap the long and short profiles to catch choosing the ring by the model's first binding.
    for (long, short, by_text, by_head) in [("ring", "near", 4_096, 8), ("near", "ring", 8, 4_096)]
    {
        let bindings = format!(
            r#"{{"match":{{"prompt_tokens":{{"min":1024}}}},"profile":"{long}"}},
               {{"profile":"{short}"}}"#
        );
        let matched = fleet_under(&bindings);
        for (at, key) in (1..=8_u8).enumerate() {
            let own = placed(&matched, key, u64::from(key), by_text, None);
            assert_eq!(own, ringed[at], "{long}: key {key}");
            let own = placed(&matched, 30 + key, u64::from(key), by_head, None);
            assert_eq!(own, headed[at], "{long}: key {key} under the heads");
        }
        for (at, (n, place)) in places.into_iter().enumerate() {
            let own = placed(&matched, 100 + n, 17, by_text, Some(place));
            assert_eq!(own, stated[at], "{long}: a stated place");
            let own = placed(&matched, 120 + n, 17, by_head, Some(place));
            assert_eq!(own, headed_at[at], "{long}: a head's stated place");
        }
        if short == "near" {
            let mut owners = BTreeSet::new();
            for turn in 1..=8_u8 {
                let lead = u64::from(turn) * 100;
                let owner = unkeyed(&by_heads, 200 + turn, lead);
                assert!(owner.is_some(), "blocks from {lead}");
                let again = unkeyed(&by_heads, 210 + turn, lead);
                assert_eq!(again, owner, "blocks from {lead}: another seed");
                let beside = unkeyed(&matched, 200 + turn, lead);
                assert_eq!(beside, owner, "blocks from {lead}: beside the key's");
                owners.insert(owner);
            }
            assert!(owners.len() > 1, "the blocks have more than one owner");
        }
    }
}

#[test]
fn two_head_rules_decide_a_matched_models_frames_each_by_its_own_depth() {
    let near = r#""near":{"score":[{"consistent-hash":{"prefix_tokens":32}}],"pick":"best"}"#;
    let far = r#""far":{"score":[{"consistent-hash":{"prefix_tokens":64}}],"pick":"best"}"#;
    let fleet_under = |profiles: &str, bindings: &str| {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{{{profiles}}},"bindings":[{bindings}]}}"#
        );
        let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
        let spec = staged(
            &document,
            &Controller::served_catalog(StageRegistry::builtin()),
        );
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        fleet(&store, &objects);
        store.apply(spec).expect("above the unbound start");
        (store, objects)
    };
    let by_near = fleet_under(near, r#"{"profile":"near"}"#);
    let by_far = fleet_under(far, r#"{"profile":"far"}"#);
    let now = Instant::now();
    type Fleet = (Arc<MemoryStore>, Arc<Objects<Members>>);
    let unkeyed = |fleet: &Fleet, id: u8, lead: u64, blocks: usize| {
        let (store, objects) = fleet;
        let mut frame = frame_for(MODEL, id, u64::from(id));
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.prompt_tokens = u32::try_from(blocks * 16).expect("a small prompt");
        let rest = (lead..).take(blocks - 2);
        facts.block_hashes = [7_u64, 8].into_iter().chain(rest).collect();
        facts.hash_kind = proto::HashKind::Token.into();
        first(&served(store, objects, frame, GATEWAY, (now, now), None))
    };
    let eight = |fleet: &Fleet, base: u8, blocks: usize| -> Vec<_> {
        let owner = |turn: u8| unkeyed(fleet, base + turn, u64::from(turn) * 100, blocks);
        (1..=8_u8).map(owner).collect()
    };
    let (short, long) = (8, 64);
    let near_alone = [eight(&by_near, 0, short), eight(&by_near, 10, long)];
    let far_alone = [eight(&by_far, 0, short), eight(&by_far, 10, long)];
    for owners in &near_alone {
        assert!(owners[0].is_some(), "{owners:?}");
        let distinct: BTreeSet<_> = owners.iter().collect();
        assert_eq!(distinct.len(), 1, "two blocks alike: {owners:?}");
    }
    for owners in &far_alone {
        let distinct: BTreeSet<_> = owners.iter().collect();
        assert!(distinct.len() > 1, "eight heads on one worker: {owners:?}");
    }
    let placed = |fleet: &Fleet, id: u8, tokens: u32, place: u64| {
        let (store, objects) = fleet;
        let mut frame = keyed(frame_for(MODEL, id, u64::from(id)), 17);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.prompt_tokens = tokens;
        facts.ring_positions = vec![place];
        first(&served(store, objects, frame, GATEWAY, (now, now), None))
    };
    let places = [
        (10_u8, 0xf73b_ad05_1bc2_1359_u64),
        (20, 0xdda2_2bac_6f8c_d08f),
    ];
    let stated = places.map(|(n, place)| placed(&by_near, 100 + n, 8, place));
    assert!(
        stated[0].is_some() && stated[0] != stated[1],
        "two places, two workers"
    );
    let under_far = places.map(|(n, place)| placed(&by_far, 100 + n, 8, place));
    assert_eq!(under_far, stated, "one lay of the ring under either depth");
    for (of_long, of_short) in [("far", "near"), ("near", "far")] {
        let bindings = format!(
            r#"{{"match":{{"prompt_tokens":{{"min":1024}}}},"profile":"{of_long}"}},
               {{"profile":"{of_short}"}}"#
        );
        let matched = fleet_under(&format!("{near},{far}"), &bindings);
        let (long_alone, short_alone) = if of_long == "far" {
            (&far_alone[1], &near_alone[0])
        } else {
            (&near_alone[1], &far_alone[0])
        };
        assert_eq!(&eight(&matched, 10, long), long_alone, "{of_long}: long");
        assert_eq!(&eight(&matched, 0, short), short_alone, "{of_long}: short");
        for (at, (n, place)) in places.into_iter().enumerate() {
            let own = placed(&matched, 100 + n, 4_096, place);
            assert_eq!(own, stated[at], "{of_long}: a long frame's place");
            let own = placed(&matched, 120 + n, 8, place);
            assert_eq!(own, stated[at], "{of_long}: a short frame's place");
        }
    }
}

#[test]
fn a_frame_beside_a_profile_of_two_depths_is_lent_its_own_bindings_ring() {
    let fleet_under = |bindings: &str| {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{{
                  "both":{{"score":[{{"consistent-hash":{{"prefix_tokens":32}}}},
                                    {{"consistent-hash":{{"prefix_tokens":64}}}}],
                          "pick":"best"}},
                  "ring":{{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"}}}},
                "bindings":[{bindings}]}}"#
        );
        let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
        let spec = staged(
            &document,
            &Controller::served_catalog(StageRegistry::builtin()),
        );
        let store = Arc::new(MemoryStore::new());
        let objects = holder(&store);
        fleet(&store, &objects);
        store.apply(spec).expect("above the unbound start");
        (store, objects)
    };
    let now = Instant::now();
    type Fleet = (Arc<MemoryStore>, Arc<Objects<Members>>);
    let placed = |(store, objects): &Fleet, id: u8, place: u64| {
        let mut frame = keyed(frame_for(MODEL, id, u64::from(id)), 17);
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.prompt_tokens = 8;
        facts.ring_positions = vec![place];
        first(&served(store, objects, frame, GATEWAY, (now, now), None))
    };
    let places = [
        (10_u8, 0xf73b_ad05_1bc2_1359_u64),
        (20, 0xdda2_2bac_6f8c_d08f),
    ];
    let under = |fleet: &Fleet, base: u8| places.map(|(n, place)| placed(fleet, base + n, place));
    let by_ring = under(&fleet_under(r#"{"profile":"ring"}"#), 0);
    assert!(
        by_ring[0].is_some() && by_ring[0] != by_ring[1],
        "two places, two workers"
    );
    let by_both = under(&fleet_under(r#"{"profile":"both"}"#), 0);
    assert!(
        by_both[0].is_some() && by_both[0] == by_both[1],
        "one key, one worker"
    );
    let long = |of_long: &str, of_short: &str| {
        fleet_under(&format!(
            r#"{{"match":{{"prompt_tokens":{{"min":1024}}}},"profile":"{of_long}"}},
               {{"profile":"{of_short}"}}"#
        ))
    };
    let of_ring = under(&long("both", "ring"), 100);
    let of_both = under(&long("ring", "both"), 100);
    assert_eq!((of_ring, of_both), (by_ring, by_both), "ring's, both's");
}

#[test]
fn a_frame_naming_a_profile_is_decided_when_the_binding_profile_sets_sent_report_delay_ms_under_a_load_limit(
) {
    let spec_at = |generation: u64, delay_ms: u32| {
        let text = format!(
            r#"{{
                "apiVersion": "smg.policy/v1",
                "generation": {generation},
                "profiles": {{
                    "p1": {{
                        "filter": ["healthy"],
                        "score": ["least-load"],
                        "pick": "best",
                        "sent_report_delay_ms": {delay_ms}
                    }},
                    "p2": {{ "filter": ["healthy"], "pick": "random" }}
                }},
                "admissions": {{
                    "adm": {{
                        "load_limits": {{
                            "single": [{{
                                "metrics": [{{ "name": "sent.requests", "multiplier": 1.0 }}],
                                "limit": 2.0
                            }}]
                        }},
                        "scheduler": {{
                            "mode": "enforce",
                            "retry_after_s": {{ "min": 1, "max": 5 }},
                            "queues": [{{ "size": 4, "timeout_ms": 100 }}]
                        }}
                    }}
                }},
                "bindings": [{{
                    "match": {{ "model": "*" }},
                    "plan": "single",
                    "profile": "p1",
                    "admission": "adm",
                    "override": "allowed"
                }}]
            }}"#
        );
        let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
        staged(
            &document,
            &Controller::served_catalog(StageRegistry::builtin()),
        )
    };
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    fleet(&store, &objects);
    store
        .apply(spec_at(1, 100))
        .expect("above the unbound start");
    let now = Instant::now();
    let decided = |id: u8, name: &[u8]| {
        served(
            &store,
            &objects,
            naming(id, name),
            GATEWAY,
            (now, now),
            None,
        )
    };

    let own = decided(1, b"p1");
    assert_eq!(shed_of(&own), None);
    assert!(first(&own).is_some());

    let overridden = decided(2, b"p2");
    assert_eq!(shed_of(&overridden), None, "valid override p2 is decided");
    assert!(first(&overridden).is_some());

    let declined = Some((ShedReason::PolicyDeclined, PROFILE_OVERRIDE));
    assert_eq!(shed_of(&decided(3, b"nobody")), declined);

    store.apply(spec_at(2, 250)).expect("next generation");
    let reloaded = decided(4, b"p2");
    assert_eq!(shed_of(&reloaded), None, "override survives reload");
    assert!(first(&reloaded).is_some());
}

#[test]
fn a_frame_naming_a_profile_is_decided_when_only_a_load_limit_justifies_sent_timing() {
    let spec_at = |generation: u64, timing: &str| {
        let text = format!(
            r#"{{
                "apiVersion": "smg.policy/v1",
                "generation": {generation},
                "profiles": {{
                    "p1": {{
                        "filter": ["healthy"],
                        "pick": "random",
                        {timing}
                    }},
                    "p2": {{ "filter": ["healthy"], "pick": "random" }}
                }},
                "admissions": {{
                    "adm": {{
                        "load_limits": {{
                            "single": [{{
                                "metrics": [{{ "name": "sent.requests", "multiplier": 1.0 }}],
                                "limit": 2.0
                            }}]
                        }},
                        "scheduler": {{
                            "mode": "enforce",
                            "retry_after_s": {{ "min": 1, "max": 5 }},
                            "queues": [{{ "size": 4, "timeout_ms": 100 }}]
                        }}
                    }}
                }},
                "bindings": [{{
                    "match": {{ "model": "*" }},
                    "plan": "single",
                    "profile": "p1",
                    "admission": "adm",
                    "override": "allowed"
                }}]
            }}"#
        );
        let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
        staged(
            &document,
            &Controller::served_catalog(StageRegistry::builtin()),
        )
    };
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    fleet(&store, &objects);
    store
        .apply(spec_at(1, r#""sent_report_delay_ms": 100"#))
        .expect("above the unbound start");
    let now = Instant::now();
    let decided = |id: u8, name: &[u8]| {
        served(
            &store,
            &objects,
            naming(id, name),
            GATEWAY,
            (now, now),
            None,
        )
    };

    let own = decided(1, b"p1");
    assert_eq!(shed_of(&own), None);
    assert!(first(&own).is_some());

    let overridden = decided(2, b"p2");
    assert_eq!(shed_of(&overridden), None, "valid override p2 is decided");
    assert!(first(&overridden).is_some());

    let declined = Some((ShedReason::PolicyDeclined, PROFILE_OVERRIDE));
    assert_eq!(shed_of(&decided(3, b"nobody")), declined);

    store
        .apply(spec_at(2, r#""sent_ttl_ms": 5000"#))
        .expect("next generation");
    let reloaded = decided(4, b"p2");
    assert_eq!(
        shed_of(&reloaded),
        None,
        "override survives reload to sent_ttl_ms"
    );
    assert!(first(&reloaded).is_some());
}
