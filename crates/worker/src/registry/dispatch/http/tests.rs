use std::{future::pending, pin::pin, sync::Barrier, thread};

use futures::poll;

use super::{
    HttpDispatchGate,
    HttpDrainState::{Drained, Pending, Stopped, Superseded},
};

#[test]
fn http_dispatch_idle_fence_is_final() {
    let gate = HttpDispatchGate::new(1);
    assert_eq!(gate.state(), Pending);
    gate.fence();
    assert_eq!(gate.state(), Drained);
    gate.fence();
    gate.supersede();
    assert!(gate.clone().try_reserve().is_none());
    assert_eq!(gate.state(), Drained);
}

#[test]
fn http_dispatch_idle_pause_is_reversible_but_never_proves_a_drain() {
    let gate = HttpDispatchGate::new(1);
    gate.pause();
    assert_eq!(gate.state(), Pending);
    assert!(gate.clone().try_reserve().is_none());
    assert!(gate.resume_after(|| assert!(gate.clone().try_reserve().is_none())));
    assert!(gate.try_reserve().is_some());
}

#[test]
fn http_dispatch_pause_and_recovery_preserve_existing_owners() {
    let gate = HttpDispatchGate::new(1);
    let first = gate.clone().try_reserve().unwrap();
    gate.pause();
    let upload = first.fork_upload();
    assert!(gate.clone().try_reserve().is_none());
    assert!(gate.resume_after(|| assert_eq!(gate.state(), Pending)));
    let second = gate.clone().try_reserve().unwrap().first_polled();
    gate.pause();
    gate.fence();
    assert_eq!(gate.state(), Pending);
    assert!(gate.clone().try_reserve().is_none());
    drop(first);
    assert_eq!(gate.state(), Stopped);
    drop(second);
    assert_eq!(gate.state(), Stopped);
    drop(upload);
    assert_eq!(gate.state(), Drained);
}

#[test]
fn http_dispatch_neither_terminal_state_allows_recovery() {
    for terminal in [Drained, Superseded] {
        let gate = HttpDispatchGate::new(1);
        gate.pause();
        if terminal == Drained {
            gate.fence();
        } else {
            gate.supersede();
        }
        gate.pause();
        assert!(!gate.resume_after(|| panic!("published a terminal gate's recovery")));
        assert_eq!(gate.state(), terminal);
        assert!(gate.try_reserve().is_none());
    }
}

#[test]
fn http_dispatch_waits_for_every_first_poll_or_abandonment() {
    let gate = HttpDispatchGate::new(1);
    let first = gate.clone().try_reserve().unwrap();
    let second = gate.clone().try_reserve().unwrap();
    gate.fence();
    assert!(gate.clone().try_reserve().is_none());
    assert_eq!(gate.state(), Pending);
    let permit = first.first_polled();
    assert_eq!(gate.state(), Pending);
    drop(second);
    assert_eq!(gate.state(), Stopped);
    drop(permit);
    assert_eq!(gate.state(), Drained);
}

#[test]
fn http_dispatch_cancel_before_first_poll_preserves_upload_owner() {
    for with_upload in [false, true] {
        let gate = HttpDispatchGate::new(1);
        let handoff = gate.clone().try_reserve().unwrap();
        gate.fence();
        let upload = with_upload.then(|| handoff.fork_upload());
        drop(handoff);
        assert_eq!(gate.state(), if with_upload { Stopped } else { Drained });
        drop(upload);
        assert_eq!(gate.state(), Drained);
    }
}

#[tokio::test]
async fn http_dispatch_cancellation_while_waiting_for_headers_releases_the_send() {
    let gate = HttpDispatchGate::new(1);
    let handoff = gate.clone().try_reserve().unwrap();
    gate.fence();
    {
        let mut send = pin!(async {
            let permit = handoff.first_polled();
            pending::<()>().await;
            permit
        });
        assert!(poll!(&mut send).is_pending());
        assert_eq!(gate.state(), Stopped);
    }
    assert_eq!(gate.state(), Drained);
}

#[test]
fn http_dispatch_response_owners_can_finish_in_either_order_after_replacement() {
    for upstream_first in [false, true] {
        let gate = HttpDispatchGate::new(1);
        let response = gate.clone().try_reserve().unwrap().first_polled();
        assert_eq!(gate.state(), Pending);
        gate.fence();
        gate.supersede();
        let upstream = response.fork();
        let (first, last) = if upstream_first {
            (upstream, response)
        } else {
            (response, upstream)
        };
        drop(first);
        assert_eq!(gate.state(), Stopped);
        assert!(gate.clone().try_reserve().is_none());
        drop(last);
        assert_eq!(gate.state(), Drained);
    }
}

#[test]
fn http_dispatch_replacement_before_fence_cannot_prove_drain() {
    let gate = HttpDispatchGate::new(1);
    let handoff = gate.clone().try_reserve().unwrap();
    gate.supersede();
    assert_eq!(gate.state(), Superseded);
    gate.fence();
    assert!(gate.clone().try_reserve().is_none());
    drop(handoff.first_polled());
    assert_eq!(gate.state(), Superseded);
}

#[test]
fn http_dispatch_concurrent_fence_cannot_miss_an_admitted_handoff() {
    let gate = HttpDispatchGate::new(1);
    let start = Barrier::new(2);
    let (at_close, handoff) = thread::scope(|scope| {
        let send = scope.spawn(|| {
            start.wait();
            gate.clone().try_reserve()
        });
        start.wait();
        gate.fence();
        (gate.state(), send.join().unwrap())
    });
    assert_eq!(at_close, if handoff.is_some() { Pending } else { Drained });
    drop(handoff);
    assert_eq!(gate.state(), Drained);
}
