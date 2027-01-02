use std::{convert::Infallible, sync::Arc};

use super::*;

fn lease(release: ReleasePoint) -> (RequestLease<Arc<()>>, std::sync::Weak<()>) {
    let probe = Arc::new(());
    let weak = Arc::downgrade(&probe);
    (
        RequestLease::new(probe, RoutingDerivatives::default(), release),
        weak,
    )
}

#[test]
fn after_dispatch_release_frees_request_but_not_the_outgoing_rendering() {
    let (lease, probe) = lease(ReleasePoint::AfterDispatch);
    let body = lease
        .serialize_with(|_| Ok::<_, Infallible>(b"abcd".to_vec()))
        .unwrap();
    assert_eq!(probe.strong_count(), 1);
    assert_eq!(lease.lock().body.released_len(), 4);

    lease.release_dispatch();

    assert_eq!(probe.strong_count(), 0, "release must free the request");
    assert_eq!(lease.lock().body.released_len(), 0);
    assert_eq!(body, b"abcd", "the attempt still owns the rendering");
}

#[test]
fn at_retry_close_keeps_request_until_drop() {
    let (lease, probe) = lease(ReleasePoint::AtRetryClose);
    lease
        .serialize_with(|_| Ok::<_, Infallible>(b"abcd".to_vec()))
        .unwrap();

    lease.release_dispatch();

    assert_eq!(probe.strong_count(), 1, "request must survive for replay");
    lease.with_view(|view| assert!(Arc::ptr_eq(view.request, &probe.upgrade().unwrap())));

    drop(lease);
    assert_eq!(probe.strong_count(), 0, "drop closes the lease");
}

#[test]
fn retry_renders_for_the_new_worker_without_changing_the_first_upload() {
    let (lease, _probe) = lease(ReleasePoint::AtRetryClose);
    let first = lease
        .serialize_with(|_| Ok::<_, Infallible>(b"first".to_vec()))
        .unwrap();
    lease.release_dispatch();
    let second = lease
        .serialize_with(|_| Ok::<_, Infallible>(b"second".to_vec()))
        .unwrap();
    assert_eq!(first, b"first");
    assert_eq!(second, b"second");
    assert_eq!(lease.lock().body.released_len(), second.len());
}

#[test]
fn sides_serialize_from_one_view_and_release_together() {
    let (lease, probe) = lease(ReleasePoint::AfterDispatch);
    let (prefill, decode) = lease
        .serialize_sides_with(|_| Ok::<_, Infallible>((b"pp".to_vec(), b"dddd".to_vec())))
        .unwrap();
    assert_eq!(lease.lock().body.released_len(), decode.len());

    lease.release_dispatch();

    assert_eq!(probe.strong_count(), 0);
    assert_eq!(prefill.as_ref(), b"pp");
    assert_eq!(decode.as_ref(), b"dddd");
}
