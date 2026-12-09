//! The cases of a sessions rule in a document one of whose bindings
//! matches by a fact of the request: the call reads a request's key off
//! the binding that takes the request, and that binding's rule pins it.
//! Each document is validated over a catalog that says its host keys a
//! request so ([`StageRegistry::keying_by_binding`]): the stock table
//! holds the bindings one request can be taken by to one key.

use super::{super::binding_labels::six, *};
use crate::tracking::TransportClass;

/// An engine over `document`, as a host that keys a request by the
/// request's own binding holds it: validated over `catalog` with that
/// word.
pub(super) fn keyed_by_binding(
    document: &PolicySpec,
    catalog: StageRegistry,
) -> &'static InProcess {
    let spec = AppliedSpec::validate_in(document, &catalog.keying_by_binding(), &[]);
    hosted(InProcess::new(spec.expect("the document validates")))
}

/// A document that matches by a prompt's size, under a view that shows a
/// stage the headers `x-talk` and `x-chat`, with every decision kept as a
/// sample. Prompts of eight tokens or more go under the first binding and
/// every other request under the second, each written as its text says.
/// The one profile takes the next worker in rotation, so a request no pin
/// holds moves on at each turn.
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

/// What a case reads of one request: the place of its worker in the list,
/// the routing value its placement names, and the binding the kept record
/// of its decision names.
pub(super) type Sent = (usize, Option<String>, Option<u32>);

/// A list of workers, as published, and an engine's requests over it: each
/// of some prompt tokens, with its headers, placed, sent and ended.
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

    /// The requests of `engine` over `list`, as published.
    pub(super) fn over(engine: &'static InProcess, list: Arc<[Arc<dyn Worker>]>) -> Self {
        Self {
            engine,
            members: PublishedList::new(Arc::clone(&list)),
            list,
            asked: Cell::new(0),
        }
    }

    /// One request of `tokens` prompt tokens that carries `headers`.
    pub(super) fn sent(&self, tokens: usize, headers: &dyn HeaderRead) -> Sent {
        self.sent_by(0, tokens, headers)
    }

    /// [`Self::sent`] by a caller whose tenant the host states by the
    /// fingerprint `tenant_hash` alone. Zero states no tenant.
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

    /// Four requests alike, one after another: the places they took.
    pub(super) fn four(&self, tokens: usize, headers: &dyn HeaderRead) -> [Sent; 4] {
        [(); 4].map(|()| self.sent(tokens, headers))
    }
}

/// Whether `sent` moved on from worker to worker, as requests no pin holds
/// do under a profile that takes turns.
pub(super) fn moved(sent: &[Sent]) -> bool {
    sent.iter().any(|(at, ..)| *at != sent[0].0)
}

/// Under a document that matches by a fact of the request, a request's key
/// is read off the binding that takes the request, and that binding's rule
/// pins it. Here a long prompt's rule reads `x-talk` and a short prompt's
/// reads `x-chat`. A keyed request goes back to its worker, turn after
/// turn, its placement names the key, and its kept record names its own
/// binding. The other binding's header is no key of a request: such a
/// request carries none, and takes the list's turns.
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
        // The requests between them moved no pin.
        assert_eq!(host.sent(tokens, own), pinned, "binding {binding}");
    }
}

/// The pins are a model's, and a rule is its binding's. A session is its
/// key within its model and its phase, so the bindings of one model share
/// a key's pin. Where both rules read one header, a session whose prompt
/// grows from one binding's range into the next keeps its worker. Where
/// they read two headers, a request under each goes to one worker when
/// the two values are equal.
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

/// A request whose binding states no rule carries no key and moves no
/// pin, whichever of the model's bindings states one. Its requests take
/// the list's turns, and the pinned session keeps its worker behind them.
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

/// A host that holds a tenant's fingerprint alone states that, as an SMG
/// gateway does, and the call reads the request's key off the tenant's own
/// binding all the same: the lookup reads the tenant as the decision does.
/// Here the tenant's binding states the rule and the last binding none, in
/// a host that states a tenant. The tenant's keyed request goes back to
/// its worker, under its own binding. Another tenant's carries no key,
/// whatever its header, and takes the list's turns.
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
    // The requests between them moved no pin.
    assert_eq!(host.sent_by(acme, 1, &session), pinned);
}

/// A canary by `percent` beside such a rule draws a keyed request by its
/// key, which the call read off the binding that takes the request. So a
/// session stays on one side while the share stands: every request of one
/// key names one profile. Over many keys both profiles decide.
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

/// A request that names its profile is keyed as any request its binding
/// takes: the call reads its key off that binding, and the binding's rule
/// pins it. Here a long prompt's binding states the rule and lets a request
/// name its profile, in a host that hands the engine a request's name. A
/// session's requests that name `turns` stay on the worker `turns` first
/// gave them, where requests of no key that name it take the list's turns.
/// The pin is the key's, whichever profile decided: the session's request
/// that names none goes to that worker too, where its binding's own profile
/// takes the list's first worker for a request of no key.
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
    // One long prompt that carries `headers` and names `name`, or names no
    // profile and takes the plain call, sent and ended: the place of its
    // worker in the list, its routing value and the profile that decided.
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
    // The rotation is moved past the list's first worker, so the pin and
    // that worker differ.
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
    // The session's request that names no profile: its binding's own
    // profile decides, and the key's pin holds it.
    let unnamed = sent(&session, None);
    assert_eq!(unnamed, (pinned.0, Some("s-1".to_owned()), "first"));
}

/// A labelled binding beside a rule and a match, in a host whose catalog
/// says both words. Here a long prompt's binding holds its workers to
/// `tier=gold`, and both bindings' rules read `x-talk`. The bindings of
/// the model share a key's pin, and the labels stand ahead of it. A
/// session's long prompt follows the pin its short prompt made where that
/// worker carries the label. Where it carries none, the long prompt is
/// placed among the workers that do, and every later one goes back to the
/// worker it took. The session's short prompts keep their worker: of a
/// key's two pins the first leads.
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
