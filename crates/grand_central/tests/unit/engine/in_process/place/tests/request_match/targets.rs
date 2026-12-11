//! A request reads the view's target source under the binding it finds
//! by its model or its own facts. The number holds it under the plain
//! ring. Beside a match by estimated uncached tokens the whole prompt
//! finds the binding that says whether the number holds.

use super::{sessions::Host, *};
use crate::engine::{decision::TARGET_WORKER, in_process::task::tests::url};

/// The header [`NUMBERED`] names as its target source.
pub(super) const TARGET: &str = "x-smg-target-worker";

/// A routing key that reads `x-talk`, with [`TARGET`] as its target
/// source.
pub(super) const NUMBERED: &str = concat!(
    r#","routing_key":{"sources":[{"header":"x-talk"},"#,
    r#"{"header":"x-smg-target-worker","target":true}]}"#
);

/// A prompt the document's first binding takes.
const LONG: &[u32] = &[7; 8];

/// Why a long prompt that names `number` is not placed by `engine` over a
/// list of four workers: `None` where it is placed.
fn unplaced(engine: &'static InProcess, number: &str) -> Option<Unplaced> {
    let members = PublishedList::new(pool(4));
    let headers = [(TARGET, number)];
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(LONG),
            ..Prompt::NONE
        },
        headers: &headers,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    engine.place(&request).err()
}

/// Both bindings use the plain ring. A prompt of either size goes to
/// the worker its number names. Without the number its key has one
/// owner. The decision records the binding that took the request.
/// A number past the list sheds it under the target's name.
#[test]
fn a_number_is_read_under_either_binding_that_takes_the_request() {
    let (engine, _) = matching(r#""prompt_tokens":{"min":8}"#, ["ring"; 2]);
    let host = Host::of(engine);
    for (tokens, index) in [(8, 0), (7, 1)] {
        for number in ["2", "0", "3", "2"] {
            let (at, _, binding) = host.sent(tokens, &[("x-talk", "t-1"), (TARGET, number)]);
            let named = (number.parse().ok(), Some(index));
            assert_eq!((Some(at), binding), named, "{number}");
        }
        let keyed = [("x-talk", "t-1")];
        let owner = host.sent(tokens, &keyed);
        assert_eq!((owner.1.as_deref(), owner.2), (Some("t-1"), Some(index)));
        for again in host.four(tokens, &keyed) {
            assert_eq!(again, owner);
        }
    }
    let past = unplaced(engine, "9");
    let missed = matches!(
        past,
        Some(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by: TARGET_WORKER,
            ..
        })
    );
    assert!(missed, "{past:?}");
}

/// The first binding matches `matcher` and the second takes the rest.
/// Both read the view's target source under their own profiles.
fn matching(matcher: &str, [first, rest]: [&str; 2]) -> (&'static InProcess, Arc<ChainIndex>) {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,"explain":{{"sample":1}},
        "view":{{"headers":["x-talk","x-chat"]{NUMBERED}}},
        "profiles":{{
          "ring":{{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"}},
          "round_robin":{{"filter":["healthy","not-overloaded","not-tried"],
            "pick":"round-robin"}}}},
        "bindings":[
          {{"match":{{{matcher}}},"profile":"{first}"}},
          {{"match":{{"model":"*"}},"profile":"{rest}"}}]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
    let catalog = StageRegistry::builtin().asking_by_placing_calls();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = InProcess::new(applied.expect("the document validates"));
    let index = Arc::new(ChainIndex::new());
    engine
        .affinity
        .set_indexes(Arc::new(Hands(Arc::clone(&index))));
    (hosted(engine), index)
}

/// Two models read one target header. The ring's requests go to the
/// workers they name, and each placement names its request's routing key.
/// The other model takes turns with the same headers: one pick decides
/// its place, so no request is made and its placement names no key.
#[test]
fn the_models_binding_decides_whether_the_number_holds_its_request() {
    let (engine, _) = matching(r#""model":"ring-model""#, ["ring", "round_robin"]);
    let placed = |model: &str, profile: &str, key: Option<&str>| {
        let list: Arc<[Arc<dyn Worker>]> = (0..4).map(|at| ready_worker(&url(at), model)).collect();
        let members = PublishedList::new(Arc::clone(&list));
        ["2", "0", "3", "2"].map(|number| {
            let headers = [("x-talk", "t-1"), (TARGET, number)];
            let request = PlaceRequest {
                headers: &headers,
                ..PlaceRequest::of(model, WorkerLists::Single(members.lent()))
            };
            let placed = engine.place(&request).expect("a placement");
            assert_eq!((placed.profile, placed.routing_key), (profile, key));
            let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placed.worker);
            list.iter().position(taken).expect("a worker of the list")
        })
    };
    assert_eq!(placed("ring-model", "ring", Some("t-1")), [2, 0, 3, 2]);
    let turns = placed(MODEL, "round_robin", None);
    assert!(overriding::rotates(&turns), "{turns:?}");
}

/// A request of `tokens` over `members` that carries `headers`.
fn asked<'a>(
    members: &'a PublishedList,
    tokens: &'a [u32],
    id: &'a str,
    headers: &'a dyn HeaderRead,
) -> PlaceRequest<'a> {
    PlaceRequest {
        prompt: Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        },
        headers,
        request_id: Some(id),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    }
}

/// The uncached tokens stated ahead of a decision and in its request.
fn stated(engine: &'static InProcess, request: &PlaceRequest<'_>) -> (u32, u32) {
    let spec = engine.standing_spec();
    let call = Call::default();
    let made = Made::asked(engine.loaded(), request, &call);
    let ahead = made.matched(spec).uncached_tokens();
    (ahead, made.make(spec).facts.uncached_tokens())
}

/// Under the plain ring a request that names its worker takes no
/// estimate. A worker holds the first 800 of a prompt's 1,600 tokens.
/// Without a number the 800 uncached tokens decide the binding. With a
/// number each statement of the call gives the whole prompt, and the
/// decision records the binding it finds. A lower bound on the first
/// binding takes the whole prompt. An upper bound takes the estimate.
#[test]
fn a_numbered_request_is_matched_by_its_whole_prompt_beside_an_estimate() {
    let long: Vec<u32> = (0..1_600).collect();
    for (bound, whole, estimated) in [(r#""min":1200"#, 0, 1), (r#""max":1199"#, 1, 0)] {
        let matcher = format!(r#""uncached_tokens":{{{bound}}}"#);
        let (engine, index) = matching(&matcher, ["ring"; 2]);
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        prompt_entry::stores(engine, &index, list[3].as_ref(), &long[..800]);
        // The worker that takes a request, and the binding its kept record
        // names.
        let sent = |id: &str, headers: &dyn HeaderRead| {
            let request = asked(&members, &long, id, headers);
            let placement = engine.place(&request).expect("a placement");
            let taken = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
            let at = list.iter().position(taken);
            let record = engine.explained(id.as_bytes());
            let binding = record.expect("the decision is kept").binding;
            (at.expect("a worker of the list"), binding)
        };
        let counts = |headers: &dyn HeaderRead| {
            let request = asked(&members, &long, "stated", headers);
            stated(engine, &request)
        };
        assert_eq!(sent("estimated", &()).1, Some(estimated), "{bound}");
        assert_eq!(counts(&()), (800, 800), "{bound}");
        for (turn, number) in ["2", "0", "3", "2"].into_iter().enumerate() {
            let id = format!("numbered-{turn}");
            let (at, binding) = sent(&id, &[(TARGET, number)]);
            let named = (number.parse().ok(), Some(whole));
            assert_eq!((Some(at), binding), named, "{bound}: {number}");
        }
        assert_eq!(counts(&[(TARGET, "2")]), (1_600, 1_600), "{bound}");
    }
}

/// Under the rotation a request with the target header takes its
/// estimate. With or without the header the 800 uncached tokens give
/// the request to the second binding.
#[test]
fn a_request_under_the_rotation_takes_its_estimate_with_the_target_header() {
    let (engine, index) = matching(r#""uncached_tokens":{"min":1200}"#, ["round_robin"; 2]);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let long: Vec<u32> = (0..1_600).collect();
    prompt_entry::stores(engine, &index, list[3].as_ref(), &long[..800]);
    let carried = [(TARGET, "2")];
    for (id, headers) in [("plain", &() as &dyn HeaderRead), ("numbered", &carried)] {
        let request = asked(&members, &long, id, headers);
        assert_eq!(stated(engine, &request), (800, 800), "{id}");
        engine.place(&request).expect("a placement");
        let record = engine.explained(id.as_bytes());
        let record = record.expect("the decision is kept");
        assert_eq!(record.binding, Some(1), "{id}");
    }
}
