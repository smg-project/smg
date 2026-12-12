use smg_worker::test_support::ready_worker;

use super::*;

const MODEL: &str = "model-a";

fn worker(at: usize) -> Arc<dyn Worker> {
    ready_worker(&format!("http://worker-{at}:8000"), MODEL)
}

/// The one mapping of a status to a class: under 400 a success, 408 and
/// 504 a timeout, any other 4xx the client's error, and a 5xx the server's
/// error where the worker answered the request, a failed connection where
/// it did not.
#[test]
fn a_status_is_classed_by_one_mapping() {
    for (status, answered, class) in [
        (200, true, TransportClass::Ok),
        (204, false, TransportClass::Ok),
        (399, true, TransportClass::Ok),
        (400, true, TransportClass::ClientError),
        (408, true, TransportClass::Timeout),
        (429, true, TransportClass::ClientError),
        (499, false, TransportClass::ClientError),
        (500, true, TransportClass::ServerError),
        (500, false, TransportClass::ConnectFailed),
        (502, false, TransportClass::ConnectFailed),
        (503, true, TransportClass::ServerError),
        (504, true, TransportClass::Timeout),
        (504, false, TransportClass::Timeout),
    ] {
        assert_eq!(
            transport_class(status, answered),
            class,
            "{status}, answered by the worker: {answered}"
        );
    }
}

/// An answer of the host's own pick is its worker and one empty word. Its
/// guard is the plain guard of the worker and keeps nothing, the handle on
/// its end is empty, and a report through the answer or the handle asks
/// nothing. It owes its send nothing, and stated nothing for the engine.
#[test]
fn an_answer_of_the_hosts_own_pick_keeps_nothing() {
    let picked = worker(0);
    let placed = Placed::from(Arc::clone(&picked));
    assert!(Arc::ptr_eq(placed.worker(), &picked));
    assert_eq!(placed.url(), "http://worker-0:8000");
    assert!(!placed.tells_end());
    assert!(!placed.owed_behind_prefill());
    assert!(!placed.keeps_side());
    assert_eq!(placed.stated(), Stated::nothing());

    let guard = placed.guard_keeping_end(Some("key"));
    assert!(guard.counts(&picked));
    assert!(guard.kept().is_none());
    assert_eq!(picked.load(), 1);
    let end = RequestEnd::of(&guard);
    assert!(end.is_empty());
    end.report(500, || panic!("an empty handle asks nothing"));
    end.report_with(|| panic!("an empty handle reads nothing"));
    placed.ended(500, || panic!("the host's own pick tells no end"));
    let asked = placed.end_of(|| panic!("the host's own pick asks for no end"));
    assert!(asked.is_empty());
    assert!(RequestEnd::kept_by_replica_of(&guard).kept().is_none());

    let (worker, unsent, _) = placed.unsent();
    assert!(Arc::ptr_eq(&worker, &picked));
    assert!(unsent.is_none());
    drop(guard);
    assert_eq!(picked.load(), 0);
}

/// A guard made ahead of its send is the guard its send hands back for an
/// answer of the host's own pick, and such a decode is asked nothing
/// again: the ask is not called, and the guard comes back as it went.
#[test]
fn a_decode_of_the_hosts_own_pick_is_asked_nothing_again() {
    let picked = worker(0);
    let placed = Placed::from(Arc::clone(&picked));
    let ahead = placed.ahead(None);
    assert_eq!(picked.load(), 1);
    let (moved, ahead) = placed.decode_again(ahead, |_, _, _| panic!("no side to ask on"));
    assert!(moved.is_none());
    let sent = placed.sent(ahead);
    assert!(sent.counts(&picked));
    assert!(sent.kept().is_none());
    assert_eq!(picked.load(), 1);
    assert!(Arc::ptr_eq(&placed.into_guarded_worker(), &picked));
}

/// Several readers share one request's end. Over an empty handle each of
/// them takes an empty one, a failed reader and a good one alike.
#[test]
fn the_readers_of_an_empty_end_take_an_empty_one() {
    let shared = SharedEnd::among(RequestEnd::default());
    let (first, second) = (shared.reader(), shared.reader());
    assert!(first.take(false).is_empty());
    assert!(second.take(true).is_empty());
    assert!(shared.take(false).is_empty());
}

/// The two records a host builds are made by their calls: what a request
/// stated, from the body's limit or from nothing, and a pair, from its two
/// answers and the prefill's runtime.
#[test]
fn the_records_a_host_builds_are_made_by_their_calls() {
    assert_eq!(Stated::of_limit(Some(64)).max_output_tokens, 64);
    assert_eq!(Stated::of_limit(None), Stated::nothing());
    let (prefill, decode) = (worker(0), worker(1));
    let runtime = prefill.metadata().spec.runtime_type;
    let pair = PlacedPair::of(
        Placed::from(Arc::clone(&prefill)),
        Placed::from(Arc::clone(&decode)),
        runtime,
    );
    assert!(Arc::ptr_eq(pair.prefill.worker(), &prefill));
    assert!(Arc::ptr_eq(pair.decode.worker(), &decode));
    assert_eq!(pair.runtime, runtime);
}

/// The decode of a pair the engine is owed nothing of keeps what its
/// request stated and no side: it is owed its ask behind the prefill, and
/// a guard made from it keeps nothing. Where nothing was stated under no
/// routing value, the answer is the host's own pick's.
#[test]
fn an_answer_that_states_keeps_no_side() {
    let stated = Stated::of_limit(Some(64));
    let placed = Placed::stating(worker(0), None, stated);
    assert!(placed.owed_behind_prefill());
    assert!(!placed.keeps_side());
    assert_eq!(placed.stated(), stated);
    assert!(placed.guard(Some("key")).kept().is_none());

    let plain = Placed::stating(worker(1), None, Stated::nothing());
    assert!(!plain.owed_behind_prefill());
}

/// What a request states of its caller rides with its limit: each call
/// writes its own words and keeps the other's, in either order. A limit
/// left out leaves the record as it came.
#[test]
fn a_callers_facts_ride_with_the_limit_a_request_states() {
    let caller = Stated::nothing().of_caller(7, -1);
    assert_eq!(
        (caller.tenant, caller.priority, caller.max_output_tokens),
        (7, -1, 0)
    );
    let both = caller.limited(Some(64));
    assert_eq!(
        (both.tenant, both.priority, both.max_output_tokens),
        (7, -1, 64)
    );
    assert_eq!(both.limited(None), both);
    assert_eq!(Stated::of_limit(Some(64)).of_caller(7, -1), both);
}

/// An answer that was issued no session id is as large as it was. The word
/// that keeps its routing value takes the room of the value's text alone,
/// and the answer is its worker's handle and one word. An issued id stands
/// behind that word, in a box of its own.
#[test]
fn an_answer_that_was_issued_no_id_keeps_its_size() {
    assert_eq!(size_of::<Named>(), size_of::<Option<Box<str>>>());
    assert_eq!(size_of::<Placed>(), size_of::<(Arc<dyn Worker>, usize)>());
}

/// The word that keeps an answer's routing value reads as the value it was
/// made of: none, a text, and the empty text, which no engine names. An id
/// issued behind it leaves each as it stood.
#[test]
fn an_issued_id_leaves_an_answers_routing_value_as_it_stood() {
    let issued = IssuedId {
        id: *b"0123456789abcdef0123456789abcdef",
        under: "x-session-id".into(),
    };
    for key in [None, Some("conv-1"), Some("")] {
        let mut named = Named::of(key);
        assert_eq!(named.key(), key);
        assert!(named.issued().is_none(), "{key:?}");
        named.issue(issued.clone());
        assert_eq!(named.key(), key, "behind the issue");
        let kept = named.issued().expect("the issued id");
        assert_eq!((&kept.id, &*kept.under), (&issued.id, "x-session-id"));
    }
}

/// An empty handle adds no tokens: the call pays the handle's one test.
/// The readers of an empty end add nothing through it either.
#[test]
fn an_empty_handle_adds_no_tokens() {
    let end = RequestEnd::default();
    end.add_tokens(7, 5);
    assert!(end.is_empty());
    let shared = SharedEnd::among(RequestEnd::default());
    shared.reader().add_tokens(7, 5);
    assert!(shared.take(false).is_empty());
}

/// A body's own size is the count its host states, in tokens, and it rides
/// with what else the request states. A record whose size was never stated
/// says zero, as one sized at zero does.
#[test]
fn a_bodys_own_size_rides_with_the_limit_and_the_caller_a_request_states() {
    let caller = Stated::of_limit(Some(64)).of_caller(7, -1);
    assert_eq!(caller.body_tokens, 0);
    let whole = caller.sized(48);
    assert_eq!(whole.body_tokens, 48);
    assert_eq!(
        (whole.tenant, whole.priority, whole.max_output_tokens),
        (7, -1, 64)
    );
    assert_eq!(whole.sized(0), caller);
    assert_eq!(Stated::nothing().sized(u32::MAX).body_tokens, u32::MAX);
}
