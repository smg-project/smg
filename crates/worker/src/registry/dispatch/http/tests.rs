use std::thread;

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod latency;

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
    // Keep successful reservations alive until the closer has observed every
    // gate. A split check/increment can otherwise hide behind a later drop.
    let gates: Vec<_> = (1..=512).map(HttpDispatchGate::new).collect();
    let start = crate::test_support::TimedBarrier::new(2);
    let (states, handoffs) = thread::scope(|scope| {
        let send = scope.spawn(|| {
            let mut handoffs = Vec::with_capacity(gates.len());
            for gate in &gates {
                start.wait();
                handoffs.push(gate.clone().try_reserve());
            }
            handoffs
        });
        let mut states = Vec::with_capacity(gates.len());
        for (i, gate) in gates.iter().enumerate() {
            start.wait();
            if i % 2 == 0 {
                thread::yield_now();
            }
            gate.fence();
            states.push(gate.state());
        }
        (states, send.join().unwrap())
    });
    for ((gate, at_close), handoff) in gates.iter().zip(states).zip(handoffs) {
        assert_eq!(at_close, if handoff.is_some() { Pending } else { Drained });
        drop(handoff);
        assert_eq!(gate.state(), Drained);
    }
}
