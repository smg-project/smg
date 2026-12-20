use super::*;

/// Aborting removes the handle, but only dropping the guard finishes a request.
#[test]
fn drain_closes_admission_and_counts_aborted_lifetimes() {
    let registry = Arc::new(RequestRegistry::default());
    let (first, _cancel) = registry.register("first").unwrap();
    assert_eq!(registry.active(), 1);
    registry.abort(&["first".to_string()]).unwrap();
    assert_eq!(registry.len(), 0);
    assert_eq!(registry.active(), 1);
    let (second, _cancel) = registry.register("first").unwrap();
    registry.set_accepting(false);
    assert!(matches!(registry.register("late"), Err(e) if e.code() == tonic::Code::Unavailable));
    drop(first);
    assert_eq!(registry.active(), 1);
    assert_eq!(registry.len(), 1);
    registry.cancel_all().unwrap();
    assert_eq!(registry.active(), 1);
    drop(second);
    assert_eq!(registry.active(), 0);
    registry.set_accepting(true);
    assert!(registry.register("resumed").is_ok());
}

/// The servicer's own probe is abortable like any request and touches
/// the active count neither on registration nor on release: its drop
/// leaves a client's lifetime counted, and the client's drop empties the
/// count.
#[test]
fn an_uncounted_registration_is_abortable_and_outside_the_active_count() {
    let registry = Arc::new(RequestRegistry::default());
    let (client, _cancel) = registry.register("client").unwrap();
    let (probe, mut cancel) = registry.register_uncounted("HEALTH_CHECK_1").unwrap();
    assert_eq!((registry.active(), registry.len()), (1, 2));
    assert_eq!(registry.abort(&["HEALTH_CHECK_1".to_string()]).unwrap(), 1);
    assert!(matches!(cancel.try_recv(), Ok(CancelReason::Abort)));
    drop(probe);
    assert_eq!(
        (registry.active(), registry.len()),
        (1, 1),
        "the probe's release leaves the client's lifetime"
    );
    drop(client);
    assert_eq!(registry.active(), 0);
}

/// While readiness is held for the planned warm-up, the warm-up's own
/// requests are admitted and every other id is refused as not serving;
/// the drain refuses the warm-up's own as well; the release admits all.
#[test]
fn a_readiness_hold_admits_only_the_warm_ups_own_requests() {
    let registry = Arc::new(RequestRegistry::default());
    registry.set_warming(true);
    assert!(registry.is_accepting(), "a hold is not a drain");
    let refused = registry
        .register("chatcmpl-1")
        .err()
        .expect("a foreign request is refused");
    assert_eq!(refused.code(), tonic::Code::Unavailable);
    assert_eq!(refused.message(), "servicer is warming up");
    assert_eq!(registry.active(), 0, "a refused request has no lifetime");
    let (own, _cancel) = registry
        .register(&format!("{WARMUP_REQUEST_ID_PREFIX}7"))
        .expect("the warm-up's own request passes");
    assert_eq!(registry.active(), 1);
    drop(own);
    // The prefix alone is not the form: a caller's id the gateway stamped
    // with its own suffix, or the bare prefix, is a foreign request.
    for crafted in [
        "smg-warmup-x-01a16586-c52f-76e8-bb8f-9f407fd9f836",
        "smg-warmup-1-01a16586-c52f-76e8-bb8f-9f407fd9f836",
        "smg-warmup-",
        "SMG-WARMUP-1",
    ] {
        let refused = registry
            .register(crafted)
            .err()
            .expect("an id that only starts with the prefix is refused");
        assert_eq!(refused.message(), "servicer is warming up", "{crafted}");
    }

    registry.set_accepting(false);
    let drained = registry
        .register(&format!("{WARMUP_REQUEST_ID_PREFIX}8"))
        .err()
        .expect("a drain closes admission to the warm-up as well");
    assert_eq!(drained.message(), "servicer is draining");
    registry.set_accepting(true);

    registry.set_warming(false);
    let (late, _cancel) = registry
        .register("chatcmpl-1")
        .expect("the release admits every request");
    drop(late);
    assert_eq!(registry.active(), 0);
}

/// A registry constructed with the lifecycle owner's nonce admits, while
/// readiness is held, the ids that carry it and nothing else: the bare
/// form a client's own `rid` can spell is refused, as are a wrong nonce,
/// a missing ordinal and a suffix after it; the release admits all.
#[test]
fn a_readiness_hold_admits_only_the_ids_that_carry_the_warm_ups_nonce() {
    let registry = Arc::new(RequestRegistry::with_warmup_nonce(Some(
        "c0ffee42".to_string(),
    )));
    registry.set_warming(true);
    let (own, _cancel) = registry
        .register("smg-warmup-c0ffee42-7")
        .expect("the warm-up's own request carries the nonce");
    drop(own);
    for crafted in [
        "smg-warmup-7",
        "smg-warmup-c0ffee43-7",
        "smg-warmup-c0ffee42-",
        "smg-warmup-c0ffee42-7-8",
        "smg-warmup-c0ffee427",
        "smg-warmup--7",
        "chatcmpl-smg-warmup-c0ffee42-7",
    ] {
        let refused = registry
            .register(crafted)
            .err()
            .expect("an id without the exact nonce form is refused");
        assert_eq!(refused.message(), "servicer is warming up", "{crafted}");
    }
    assert_eq!(registry.active(), 0);
    registry.set_warming(false);
    let (late, _cancel) = registry
        .register("smg-warmup-7")
        .expect("the release admits every request, the bare form too");
    drop(late);
}
