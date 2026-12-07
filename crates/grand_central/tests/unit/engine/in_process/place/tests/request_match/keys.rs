//! The cases of a routing key in a document one of whose bindings matches
//! by a fact of the request: the call reads a request's key off the sources
//! of the binding that takes the request. Each document is validated over a
//! catalog that says its host keys a request so
//! ([`StageRegistry::keying_by_binding`]): the stock table refuses the key
//! there.

use super::{
    sessions::{by_size, keyed_by_binding, moved, Host},
    *,
};

/// A routing key that reads `x-talk`, under a sessions rule that pins it.
const TALK_PINNED: &str =
    r#","routing_key":{"sources":[{"header":"x-talk"}]},"sessions":{"ttl_s":600}"#;

/// A routing key that reads `x-chat`, else the request's own id, under no
/// rule.
const CHAT_OR_ID: &str = r#","routing_key":{"sources":[{"header":"x-chat"},{"rid":true}]}"#;

/// Under a document that matches by a fact of the request, a request's
/// routing key is read off the sources of the binding that takes it. Here
/// a long prompt's binding reads `x-talk` and pins its key by a sessions
/// rule, and a short prompt's reads `x-chat`, else the request's own id,
/// under no rule. A long prompt goes back to its key's worker turn after
/// turn, its placement names the key, and the other binding's header is no
/// key of it. A short prompt's placement names its own binding's key, by
/// the first source that holds a value. No rule pins it: its requests take
/// the list's turns.
#[test]
fn a_routing_key_is_read_off_the_binding_that_takes_the_request() {
    let host = Host::of(by_size(TALK_PINNED, CHAT_OR_ID));
    let (talk, chat) = ([("x-talk", "t-1")], [("x-chat", "c-1")]);
    let pinned = host.sent(8, &talk);
    assert_eq!((pinned.1.as_deref(), pinned.2), (Some("t-1"), Some(0)));
    for again in host.four(8, &talk) {
        assert_eq!(again, pinned);
    }
    // The other binding's header is no key of a long prompt.
    let unkeyed = host.four(8, &chat);
    assert!(moved(&unkeyed), "{unkeyed:?}");
    for (_, key, at) in unkeyed {
        assert_eq!((key, at), (None, Some(0)));
    }
    assert_eq!(host.sent(8, &talk), pinned);
    // A short prompt is keyed by its own binding's sources, in their
    // order: the header where the request carries it, else its own id.
    let by_chat = host.four(7, &chat);
    assert!(moved(&by_chat), "{by_chat:?}");
    for (_, key, at) in by_chat {
        assert_eq!((key.as_deref(), at), (Some("c-1"), Some(1)));
    }
    for (_, key, at) in host.four(7, &talk) {
        let key = key.expect("the request's own id is its key");
        assert!(key.starts_with("request-"), "{key}");
        assert_eq!(at, Some(1));
    }
    // The requests between them moved no pin.
    assert_eq!(host.sent(8, &talk), pinned);
}

/// A request whose binding names no source carries no key, whichever of
/// the model's bindings names one. Its requests take the list's turns, and
/// the keyed session keeps its worker behind them.
#[test]
fn a_request_whose_binding_names_no_source_carries_no_key() {
    let talk = [("x-talk", "t-1")];
    for (long, short, keyed, plain) in [(TALK_PINNED, "", 8, 7), ("", TALK_PINNED, 7, 8)] {
        let host = Host::of(by_size(long, short));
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

/// A key's source may be the header its binding matches by. Here the first
/// binding takes the requests that carry `x-talk`, keys them by that
/// header less its turn and retry suffixes, and pins the key. Every turn
/// of one conversation resolves to that binding, carries one key and goes
/// to one worker. A request without the header is the second binding's
/// and carries none. The match reads the header as it was sent: a debug
/// build holds, at each making, that the binding found ahead of the key
/// is the one the decision finds.
#[test]
fn a_key_of_the_matched_header_leaves_its_lineage() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "view":{"headers":["x-talk"]},
        "profiles":{"turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","header":{"name":"x-talk"}},"profile":"turns",
           "routing_key":{"sources":[{"header":"x-talk"}],"strip_lineage":true},
           "sessions":{"ttl_s":600}},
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

/// A target source stands in a key under a match by the model alone, over
/// the catalog that keys by the binding too, and is read as before: a
/// request that names a worker by its number goes to that worker, and one
/// that names none takes the list's turns. A document that matches by a
/// fact of the request refuses the source by its path.
#[test]
fn a_target_source_under_a_match_by_the_model_alone_places_as_before() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-talk"]},
        "profiles":{"turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*"},"profile":"turns",
           "routing_key":{"sources":[{"header":"x-talk"},
             {"header":"x-smg-target-worker","target":true}]}}]}"#;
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
    let turns: BTreeSet<usize> = (0..4).map(|_| placed(&())).collect();
    assert_eq!(turns.len(), 4);

    let mut matching = document.clone();
    let mut asking = matching.bindings[0].clone();
    asking.matcher.prompt_tokens = serde_json::from_str(r#"{"min":8}"#).ok();
    asking.routing_key = None;
    matching.bindings.insert(0, asking);
    let catalog = StageRegistry::builtin().keying_by_binding();
    let refused = AppliedSpec::validate_in(&matching, &catalog, &[]).err();
    assert_eq!(
        refused.map(|refusal| refusal.to_string()).as_deref(),
        Some(concat!(
            "bindings[1].routing_key.sources[1].target: a target source in a document that ",
            "matches by a fact of the request is not in this build"
        ))
    );
}
