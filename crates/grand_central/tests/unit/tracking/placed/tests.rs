use smg_worker::test_support::ready_worker;

use super::*;

const MODEL: &str = "model-a";

fn worker(at: usize) -> Arc<dyn Worker> {
    ready_worker(&format!("http://worker-{at}:8000"), MODEL)
}

/// Except for 504 (timeout), a 5xx with no worker response means a failed connection.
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

/// A host pick keeps one empty word beside the worker and owes no send or end report.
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

/// A host pick skips the decode callback and returns the guard made before the send.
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

#[test]
fn the_readers_of_an_empty_end_take_an_empty_one() {
    let shared = SharedEnd::among(RequestEnd::default());
    let (first, second) = (shared.reader(), shared.reader());
    assert!(first.take(false).is_empty());
    assert!(second.take(true).is_empty());
    assert!(shared.take(false).is_empty());
}

/// `PlacedPair::of` takes the selected prefill worker's runtime.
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

/// Stated facts still require `decode_again` after prefill. With no side it skips the callback.
#[test]
fn an_answer_that_states_keeps_no_side() {
    let stated = Stated::of_limit(Some(64));
    let placed = Placed::stating(worker(0), None, stated);
    assert!(placed.owed_behind_prefill());
    assert!(!placed.keeps_side());
    assert_eq!(placed.stated(), stated);
    assert!(placed.guard(Some("key")).kept().is_none());

    // With neither facts nor a routing key, `stating` gives the same answer as a host pick.
    let plain = Placed::stating(worker(1), None, Stated::nothing());
    assert!(!plain.owed_behind_prefill());
}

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

/// Boxing an issued ID with its key keeps answers without an ID from growing.
#[test]
fn an_answer_that_was_issued_no_id_keeps_its_size() {
    assert_eq!(size_of::<Named>(), size_of::<Option<Box<str>>>());
    assert_eq!(size_of::<Placed>(), size_of::<(Arc<dyn Worker>, usize)>());
}

/// The engine never names an empty key, but `Named` must distinguish it from `None`.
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

/// On an empty `RequestEnd`, `add_tokens` costs only the check for emptiness.
#[test]
fn an_empty_handle_adds_no_tokens() {
    let end = RequestEnd::default();
    end.add_tokens(7, 5);
    assert!(end.is_empty());
    let shared = SharedEnd::among(RequestEnd::default());
    shared.reader().add_tokens(7, 5);
    assert!(shared.take(false).is_empty());
}

/// The host's token count uses the same zero for an unstated body size and an explicit zero.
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
