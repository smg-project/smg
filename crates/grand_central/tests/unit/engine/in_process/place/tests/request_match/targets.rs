//! The cases of a target source in a document one of whose bindings
//! matches by a fact of the request: the call reads the number a request
//! names its worker by off the key of the binding that takes the request,
//! and off no other binding's. Each document is validated over a catalog
//! that says its host keys a request by the request's own binding
//! ([`StageRegistry::keying_by_binding`]): the stock table refuses the key
//! there. Beside a match by the estimated uncached tokens that binding is
//! the one the request's whole prompt finds, and a request that carries
//! the number takes no estimate.

use super::{
    sessions::{by_size, moved, Host},
    *,
};
use crate::engine::decision::TARGET_WORKER;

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

/// Under a document that matches by a fact of the request, the number a
/// request names its worker by is read off the key of the binding that
/// takes the request. Here a long prompt's binding names the target
/// source and a short prompt's names no source. A long prompt that carries
/// a number goes to the worker the number counts, and to no other, and the
/// record kept of its decision names its own binding: the number and the
/// decision are of one binding. A number that reaches no worker sheds the
/// request under the name of a named worker. The same request with a short
/// prompt is the second binding's: it names no worker, whatever the other
/// binding of its model names, and takes the list's turns as that
/// binding's profile places it.
#[test]
fn a_number_is_read_off_the_binding_that_takes_the_request() {
    let engine = by_size(NUMBERED, "", "{}");
    let host = Host::of(engine);
    for number in ["2", "0", "3", "2"] {
        let (at, _, binding) = host.sent(8, &[(TARGET, number)]);
        let named = (number.parse().ok(), Some(0));
        assert_eq!((Some(at), binding), named, "{number}");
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
    // A long prompt that carries no number takes the list's turns.
    assert!(moved(&host.four(8, &())));
    // A short prompt's binding names no source: its request names no
    // worker, and the header is no number of it.
    let short = host.four(7, &[(TARGET, "2")]);
    assert!(moved(&short), "{short:?}");
    assert!(short.iter().all(|(.., binding)| *binding == Some(1)));
}

/// The other way: a long prompt's binding names no source, and a short
/// prompt's names the target source. A long prompt that carries a number
/// names no worker and takes the list's turns. A short prompt goes to the
/// worker its number counts, under its own binding.
#[test]
fn a_request_whose_binding_names_no_target_source_names_no_worker() {
    let host = Host::of(by_size("", NUMBERED, "{}"));
    let long = host.four(8, &[(TARGET, "2")]);
    assert!(moved(&long), "{long:?}");
    assert!(long.iter().all(|(.., binding)| *binding == Some(0)));
    for number in ["2", "0", "3", "2"] {
        let (at, _, binding) = host.sent(7, &[(TARGET, number)]);
        let named = (number.parse().ok(), Some(1));
        assert_eq!((Some(at), binding), named, "{number}");
    }
}

/// A document whose first binding matches by a request's estimated
/// uncached tokens, within `bound`, and whose second takes every other
/// request. Each binding is written as its text says, under one profile
/// that takes turns, with every decision kept as a sample. The engine is
/// one of a host of the placing calls, over an index of cache events that
/// host hands.
fn by_estimate(bound: &str, first: &str, second: &str) -> (&'static InProcess, Arc<ChainIndex>) {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,"explain":{{"sample":1}},
        "view":{{"headers":["x-talk","x-chat"]}},
        "profiles":{{"turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
        "bindings":[
          {{"match":{{"model":"*","uncached_tokens":{{{bound}}}}},"profile":"turns"{first}}},
          {{"match":{{"model":"*"}},"profile":"turns"{second}}}]}}"#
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

/// Under a document that matches by the estimated uncached tokens, the
/// number a request names its worker by is read off the key of the binding
/// that its whole prompt finds, and a request that carries the number takes
/// no estimate. Here both bindings name the target source, and a worker
/// holds the first 800 of a prompt's 1,600 tokens. The prompt with no
/// number is decided by its one estimate, the 800 tokens no worker holds.
/// With a number it goes to the worker the number counts, under the
/// binding its whole prompt finds: every statement of its call states the
/// prompt whole, and the record kept of its decision names that binding.
/// The first binding states a lower end of the estimate, then an upper
/// end: the whole prompt finds it, then the estimate does.
#[test]
fn a_numbered_request_is_matched_by_its_whole_prompt_beside_an_estimate() {
    let long: Vec<u32> = (0..1_600).collect();
    for (bound, whole, estimated) in [(r#""min":1200"#, 0, 1), (r#""max":1199"#, 1, 0)] {
        let (engine, index) = by_estimate(bound, NUMBERED, NUMBERED);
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
        // What the statements of one call state of a request's uncached
        // tokens: the facts stated with no request made, and its making.
        let spec = engine.standing_spec();
        let stated = |headers: &dyn HeaderRead| {
            let request = asked(&members, &long, "stated", headers);
            let call = Call::default();
            let made = Made::asked(engine.loaded(), &request, &call);
            let ahead = made.matched(spec).uncached_tokens();
            (ahead, made.make(spec).facts.uncached_tokens())
        };
        assert_eq!(sent("estimated", &()).1, Some(estimated), "{bound}");
        assert_eq!(stated(&()), (800, 800), "{bound}");
        for (turn, number) in ["2", "0", "3", "2"].into_iter().enumerate() {
            let id = format!("numbered-{turn}");
            let (at, binding) = sent(&id, &[(TARGET, number)]);
            let named = (number.parse().ok(), Some(whole));
            assert_eq!((Some(at), binding), named, "{bound}: {number}");
        }
        assert_eq!(stated(&[(TARGET, "2")]), (1_600, 1_600), "{bound}");
    }
}
