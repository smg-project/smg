//! A routing key defined in the view applies across bindings. Without it, the matched
//! binding's sessions rule supplies the key, if any. Debug builds check that the binding
//! found before key extraction agrees with the decision's binding.

use super::{
    sessions::{by_size, keyed_by_binding, moved, Host},
    *,
};

const TALK_PINNED: &str = r#","sessions":"talk""#;
const RULES: &str =
    r#"{"talk":{"sticky_header":"x-talk","ttl_s":600},"chat":{"sticky_header":"x-chat"}}"#;

#[test]
fn a_routing_key_is_read_off_the_binding_that_takes_the_request() {
    let chat_rule = r#","sessions":"chat""#;
    let host = Host::of(by_size(TALK_PINNED, chat_rule, RULES));
    let (talk, chat) = ([("x-talk", "t-1")], [("x-chat", "c-1")]);
    let pinned = host.sent(8, &talk);
    assert_eq!((pinned.1.as_deref(), pinned.2), (Some("t-1"), Some(0)));
    for again in host.four(8, &talk) {
        assert_eq!(again, pinned);
    }
    let unkeyed = host.four(8, &chat);
    assert!(moved(&unkeyed), "{unkeyed:?}");
    for (_, key, at) in unkeyed {
        assert_eq!((key, at), (None, Some(0)));
    }
    assert_eq!(host.sent(8, &talk), pinned);
    for (_, key, at) in host.four(7, &chat) {
        assert_eq!((key.as_deref(), at), (Some("c-1"), Some(1)));
    }
    for (_, key, at) in host.four(7, &talk) {
        assert_eq!((key, at), (None, Some(1)));
    }
    assert_eq!(host.sent(8, &talk), pinned);
}

#[test]
fn a_request_whose_binding_names_no_source_carries_no_key() {
    let talk = [("x-talk", "t-1")];
    for (long, short, keyed, plain) in [(TALK_PINNED, "", 8, 7), ("", TALK_PINNED, 7, 8)] {
        let host = Host::of(by_size(long, short, RULES));
        let pinned = host.sent(keyed, &talk);
        assert_eq!(pinned.1.as_deref(), Some("t-1"), "a key on {keyed} tokens");
        let unkeyed = host.four(plain, &talk);
        assert!(moved(&unkeyed), "{unkeyed:?}");
        assert!(
            unkeyed.iter().all(|(_, key, _)| key.is_none()),
            "{unkeyed:?}"
        );
        assert_eq!(host.sent(keyed, &talk), pinned, "a key on {keyed} tokens");
    }
}

/// `strip_lineage` removes turn and retry suffixes from the key. Matching sees the raw header.
#[test]
fn a_key_of_the_matched_header_leaves_its_lineage() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "view":{"headers":["x-talk"],
          "routing_key":{"sources":[{"header":"x-talk"}],"strip_lineage":true}},
        "profiles":{"turns":{"filter":["healthy"],"pick":"round-robin"}},
        "sessions":{"sticky":{"ttl_s":600}},
        "bindings":[
          {"match":{"model":"*","header":{"name":"x-talk"}},"profile":"turns",
           "sessions":"sticky"},
          {"match":{"model":"*"},"profile":"turns"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let host = Host::of(keyed_by_binding(&document, StageRegistry::builtin()));
    let first = host.sent(1, &[("x-talk", "conv_t1")]);
    assert_eq!((first.1.as_deref(), first.2), (Some("conv"), Some(0)));
    for turn in ["conv_t2", "conv_t2_r1", "conv_t9_r3", "conv"] {
        assert_eq!(host.sent(1, &[("x-talk", turn)]), first, "{turn}");
    }
    let plain = host.four(1, &());
    assert!(moved(&plain), "{plain:?}");
    for (_, key, at) in plain {
        assert_eq!((key, at), (None, Some(1)));
    }
    assert_eq!(host.sent(1, &[("x-talk", "conv_t3")]), first);
}

/// The plain ring honors a target even with binding-based keys. See `targets` for request matches.
#[test]
fn a_target_source_under_a_match_by_the_model_alone_places_as_before() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-talk"],"routing_key":{"sources":[{"header":"x-talk"},
          {"header":"x-smg-target-worker","target":true}]}},
        "profiles":{"ring":{"filter":["healthy"],"score":["consistent-hash"],
          "pick":"best"}},
        "bindings":[{"match":{"model":"*"},"profile":"ring"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let engine = keyed_by_binding(&document, StageRegistry::builtin());
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let placed = |headers: &dyn HeaderRead| {
        let request = PlaceRequest {
            headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placement = engine.place(&request).expect("a placement");
        let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
        list.iter().position(taken).expect("a worker of the list")
    };
    for number in ["2", "0", "3", "2"] {
        let named = [("x-smg-target-worker", number)];
        assert_eq!(placed(&named).to_string(), number);
    }
    let keyed = [("x-talk", "t-1")];
    let owner = placed(&keyed);
    for turn in 0..4 {
        assert_eq!(placed(&keyed), owner, "turn {turn}: the key's owner");
    }
}
