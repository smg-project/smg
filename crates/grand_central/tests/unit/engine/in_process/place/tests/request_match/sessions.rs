//! The matched binding supplies the sessions rule. Pins are shared by key within a model
//! and phase, even when two rules read the same value from different headers.

use super::{super::binding_labels::six, *};
use crate::tracking::TransportClass;

/// For request matches, `StageRegistry::keying_by_binding` lets overlapping bindings
/// name different keys. The stock registry requires those bindings to agree on one key.
pub(super) fn keyed_by_binding(
    document: &PolicySpec,
    catalog: StageRegistry,
) -> &'static InProcess {
    let spec = AppliedSpec::validate_in(document, &catalog.keying_by_binding(), &[]);
    hosted(InProcess::new(spec.expect("the document validates")))
}

/// Round-robin makes unpinned requests visible because they change workers.
pub(super) fn by_size(long: &str, short: &str, rules: &str) -> &'static InProcess {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,"explain":{{"sample":1}},
        "view":{{"headers":["x-talk","x-chat"]}},
        "profiles":{{"turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
        "sessions":{rules},
        "bindings":[
          {{"match":{{"model":"*","prompt_tokens":{{"min":8}}}},"profile":"turns"{long}}},
          {{"match":{{"model":"*"}},"profile":"turns"{short}}}]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
    keyed_by_binding(&document, StageRegistry::builtin())
}

const TWO_RULES: &str = r#"{"talk":{"sticky_header":"x-talk"},"chat":{"sticky_header":"x-chat"}}"#;
const BY_TALK: &str = r#","sessions":"talk""#;
const BY_CHAT: &str = r#","sessions":"chat""#;

const ONE_RULE: &str = r#"{"sticky":{"sticky_header":"x-talk"}}"#;
const STICKY: &str = r#","sessions":"sticky""#;

/// The placement's worker index and routing value, then the recorded binding index.
pub(super) type Sent = (usize, Option<String>, Option<u32>);

pub(super) struct Host {
    engine: &'static InProcess,
    list: Arc<[Arc<dyn Worker>]>,
    members: PublishedList,
    asked: Cell<u32>,
}

impl Host {
    /// The requests of `engine` over a list of four workers.
    pub(super) fn of(engine: &'static InProcess) -> Self {
        Self::over(engine, pool(4))
    }

    pub(super) fn over(engine: &'static InProcess, list: Arc<[Arc<dyn Worker>]>) -> Self {
        Self {
            engine,
            members: PublishedList::new(Arc::clone(&list)),
            list,
            asked: Cell::new(0),
        }
    }

    pub(super) fn sent(&self, tokens: usize, headers: &dyn HeaderRead) -> Sent {
        self.sent_by(0, tokens, headers)
    }

    /// A gateway may supply only a tenant fingerprint. Zero means no tenant.
    fn sent_by(&self, tenant_hash: u64, tokens: usize, headers: &dyn HeaderRead) -> Sent {
        let id = format!("request-{}", self.asked.replace(self.asked.get() + 1));
        let ids = [7; 8];
        let request = PlaceRequest {
            tenant_hash,
            prompt: Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            },
            headers,
            request_id: Some(&id),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(self.members.lent()))
        };
        let mut placement = self.engine.place(&request).expect("a placement");
        placement.sent(Side::Single);
        let key = placement.routing_key.map(str::to_owned);
        let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
        let at = self.list.iter().position(taken);
        placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
        let record = self.engine.explained(id.as_bytes());
        let binding = record.expect("the decision is kept").binding;
        (at.expect("a worker of the list"), key, binding)
    }

    pub(super) fn four(&self, tokens: usize, headers: &dyn HeaderRead) -> [Sent; 4] {
        [(); 4].map(|()| self.sent(tokens, headers))
    }
}

pub(super) fn moved(sent: &[Sent]) -> bool {
    sent.iter().any(|(at, ..)| *at != sent[0].0)
}

#[test]
fn a_keyed_request_is_pinned_under_the_rule_of_the_binding_that_takes_it() {
    let host = Host::of(by_size(BY_TALK, BY_CHAT, TWO_RULES));
    let (talk, chat) = ([("x-talk", "t-1")], [("x-chat", "c-1")]);
    for (tokens, own, other, binding) in [
        (8, &talk as &dyn HeaderRead, &chat as &dyn HeaderRead, 0),
        (7, &chat, &talk, 1),
    ] {
        let key = if binding == 0 { "t-1" } else { "c-1" };
        let pinned = host.sent(tokens, own);
        assert_eq!(pinned.1.as_deref(), Some(key), "binding {binding}");
        assert_eq!(pinned.2, Some(binding));
        for again in host.four(tokens, own) {
            assert_eq!(again, pinned, "binding {binding}");
        }
        let unkeyed = host.four(tokens, other);
        assert!(moved(&unkeyed), "{unkeyed:?}");
        for (_, key, at) in unkeyed {
            assert_eq!((key, at), (None, Some(binding)));
        }
        assert_eq!(host.sent(tokens, own), pinned, "binding {binding}");
    }
}

#[test]
fn the_bindings_of_a_model_share_a_keys_pin() {
    let one = Host::of(by_size(STICKY, STICKY, ONE_RULE));
    let session = [("x-talk", "s-1")];
    let (pinned, key, binding) = one.sent(7, &session);
    assert_eq!((key.as_deref(), binding), (Some("s-1"), Some(1)));
    for grown in one.four(8, &session) {
        assert_eq!(grown, (pinned, Some("s-1".to_owned()), Some(0)));
    }

    let two = Host::of(by_size(BY_TALK, BY_CHAT, TWO_RULES));
    let (talk, chat) = ([("x-talk", "v-1")], [("x-chat", "v-1")]);
    let (pinned, _, binding) = two.sent(7, &chat);
    assert_eq!(binding, Some(1));
    for under_talk in two.four(8, &talk) {
        assert_eq!(under_talk, (pinned, Some("v-1".to_owned()), Some(0)));
    }
}

#[test]
fn a_request_whose_binding_states_no_rule_carries_no_key() {
    let session = [("x-talk", "s-1")];
    for (long, short, ruled, plain) in [(STICKY, "", 8, 7), ("", STICKY, 7, 8)] {
        let host = Host::of(by_size(long, short, ONE_RULE));
        let pinned = host.sent(ruled, &session);
        assert_eq!(pinned.1.as_deref(), Some("s-1"), "a rule on {ruled} tokens");
        let unkeyed = host.four(plain, &session);
        assert!(moved(&unkeyed), "{unkeyed:?}");
        assert!(
            unkeyed.iter().all(|(_, key, _)| key.is_none()),
            "{unkeyed:?}"
        );
        assert_eq!(
            host.sent(ruled, &session),
            pinned,
            "a rule on {ruled} tokens"
        );
    }
}

/// Key lookup must read the tenant fingerprint the same way the decision does.
#[test]
fn a_tenant_stated_by_its_fingerprint_is_keyed_by_the_rule_of_its_binding() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "view":{"headers":["x-talk"]},
        "profiles":{"turns":{"filter":["healthy"],"pick":"round-robin"}},
        "tenants":{"acme":{}},
        "sessions":{"sticky":{"sticky_header":"x-talk"}},
        "bindings":[
          {"match":{"model":"*","tenant":"acme"},"profile":"turns",
           "sessions":"sticky"},
          {"match":{"model":"*"},"profile":"turns"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let catalog = StageRegistry::builtin().stating_tenants();
    let host = Host::of(keyed_by_binding(&document, catalog));
    let session = [("x-talk", "s-1")];
    let (acme, other) = (fingerprint(b"acme"), fingerprint(b"other"));
    let pinned = host.sent_by(acme, 1, &session);
    assert_eq!((pinned.1.as_deref(), pinned.2), (Some("s-1"), Some(0)));
    for turn in 0..4 {
        assert_eq!(host.sent_by(acme, 1, &session), pinned, "turn {turn}");
    }
    let unkeyed = [(); 4].map(|()| host.sent_by(other, 1, &session));
    assert!(moved(&unkeyed), "{unkeyed:?}");
    for (_, key, binding) in unkeyed {
        assert_eq!((key, binding), (None, Some(1)));
    }
    assert_eq!(host.sent_by(acme, 1, &session), pinned);
}

/// A percentage canary keeps a key on one side while the share stays fixed.
#[test]
fn a_canary_beside_a_rule_and_a_match_draws_a_session_by_its_key() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-talk"]},
        "profiles":{
          "turns":{"filter":["healthy"],"pick":"round-robin"},
          "next":{"filter":["healthy"],"pick":"random"}},
        "sessions":{"sticky":{"sticky_header":"x-talk"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"turns",
           "sessions":"sticky",
           "canary":{"profile":"next","percent":50}},
          {"match":{"model":"*"},"profile":"turns"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let engine = keyed_by_binding(&document, StageRegistry::builtin());
    let members = PublishedList::new(pool(4));
    let decided_by = |key: &str| {
        let (headers, ids) = ([("x-talk", key)], [7; 8]);
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..]),
                ..Prompt::NONE
            },
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).expect("a placement").profile
    };
    let mut next = 0;
    for session in 0..64 {
        let key = format!("talk-{session}");
        let first = decided_by(&key);
        for _ in 0..4 {
            assert_eq!(decided_by(&key), first, "{key}");
        }
        next += u32::from(first == "next");
    }
    assert!(
        (12..=52).contains(&next),
        "{next} of 64 keys at a share of 50"
    );
}

/// A session pinned under an override keeps its worker when the next request names no profile.
#[test]
fn a_named_request_of_a_session_is_pinned_by_the_rule_of_its_binding() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-talk"]},
        "profiles":{
          "first":{"filter":["healthy"],"pick":"passthrough"},
          "turns":{"filter":["healthy"],"pick":"round-robin"}},
        "sessions":{"sticky":{"sticky_header":"x-talk"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"first",
           "override":"allowed","sessions":"sticky"},
          {"match":{"model":"*"},"profile":"turns"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let engine = keyed_by_binding(&document, StageRegistry::builtin().naming_profiles());
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let sent = |headers: &dyn HeaderRead, name: Option<&str>| {
        let ids = [7; 8];
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..]),
                ..Prompt::NONE
            },
            headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placed = match name {
            Some(name) => engine.place_overriding(&request, name.as_bytes()),
            None => engine.place(&request),
        };
        let mut placement = placed.expect("a placement");
        placement.sent(Side::Single);
        let key = placement.routing_key.map(str::to_owned);
        let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
        let at = list.iter().position(taken).expect("a worker of the list");
        let profile = placement.profile;
        placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
        (at, key, profile)
    };
    let session = [("x-talk", "s-1")];
    assert_eq!(sent(&(), None), (0, None, "first"));
    // Advance past worker zero so passthrough alone cannot explain a hit on the pin.
    let reached = (0..4).any(|_| sent(&(), Some("turns")).0 == 0);
    assert!(reached, "the rotation reaches the list's first worker");
    let pinned = sent(&session, Some("turns"));
    assert_ne!(pinned.0, 0, "the rotation moved on");
    assert_eq!((pinned.1.as_deref(), pinned.2), (Some("s-1"), "turns"));
    for turn in 0..4 {
        assert_eq!(sent(&session, Some("turns")), pinned, "turn {turn}");
    }
    let unkeyed = [(); 4].map(|()| sent(&(), Some("turns")));
    let stayed = unkeyed.iter().all(|(at, ..)| *at == unkeyed[0].0);
    assert!(!stayed, "{unkeyed:?}");
    assert!(
        unkeyed.iter().all(|(_, key, _)| key.is_none()),
        "{unkeyed:?}"
    );
    let unnamed = sent(&session, None);
    assert_eq!(unnamed, (pinned.0, Some("s-1".to_owned()), "first"));
}

/// Labels apply before pins. A second pin for gold workers preserves the first for short prompts.
#[test]
fn a_labelled_bindings_session_is_pinned_among_the_workers_that_carry_its_labels() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "view":{"headers":["x-talk"],"labels":["tier=gold"]},
        "profiles":{"turns":{"filter":["healthy"],"pick":"round-robin"}},
        "sessions":{"sticky":{"sticky_header":"x-talk"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"labels":["tier=gold"],
           "profile":"turns","sessions":"sticky"},
          {"match":{"model":"*"},"profile":"turns","sessions":"sticky"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let engine = keyed_by_binding(&document, StageRegistry::builtin().holding_labels());
    // `tier=gold` stands at 0, 1 and 4 of the six.
    let host = Host::over(engine, six());
    let gold = [0, 1, 4];
    let (mut followed, mut placed_again) = (0, 0);
    for session in 0..12 {
        let value = format!("s-{session}");
        let headers = [("x-talk", value.as_str())];
        let short = host.sent(7, &headers);
        assert_eq!((short.1.as_deref(), short.2), (Some(&*value), Some(1)));
        let long = host.sent(8, &headers);
        assert_eq!((long.1.as_deref(), long.2), (Some(&*value), Some(0)));
        assert!(gold.contains(&long.0), "{value}: held to {}", long.0);
        if gold.contains(&short.0) {
            assert_eq!(long.0, short.0, "{value}: its pin carries the label");
            followed += 1;
        } else {
            placed_again += 1;
        }
        for again in host.four(8, &headers) {
            assert_eq!(again, long, "{value}");
        }
        for again in host.four(7, &headers) {
            assert_eq!(again, short, "{value}");
        }
    }
    assert!(
        followed > 0 && placed_again > 0,
        "{followed} followed a pin, {placed_again} were placed again"
    );
}
