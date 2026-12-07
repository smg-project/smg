//! The cases of a target source in a document one of whose bindings
//! matches by a fact of the request: the call reads the number a request
//! names its worker by off the key of the binding that takes the request,
//! and off no other binding's. Each document is validated over a catalog
//! that says its host keys a request by the request's own binding
//! ([`StageRegistry::keying_by_binding`]): the stock table refuses the key
//! there.

use super::{
    sessions::{by_size, moved, Host},
    *,
};
use crate::engine::decision::TARGET_WORKER;

/// The header [`NUMBERED`] names as its target source.
const TARGET: &str = "x-smg-target-worker";

/// A routing key that reads `x-talk`, with [`TARGET`] as its target
/// source.
const NUMBERED: &str = concat!(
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
    let engine = by_size(NUMBERED, "");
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
    let host = Host::of(by_size("", NUMBERED));
    let long = host.four(8, &[(TARGET, "2")]);
    assert!(moved(&long), "{long:?}");
    assert!(long.iter().all(|(.., binding)| *binding == Some(0)));
    for number in ["2", "0", "3", "2"] {
        let (at, _, binding) = host.sent(7, &[(TARGET, number)]);
        let named = (number.parse().ok(), Some(1));
        assert_eq!((Some(at), binding), named, "{number}");
    }
}
