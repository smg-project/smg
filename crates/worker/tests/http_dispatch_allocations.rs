#![cfg(feature = "runtime")]

#[path = "common/counting_alloc.rs"]
mod counting_alloc;

use std::{hint::black_box, sync::Arc};

use counting_alloc::calls_of;
use smg_worker::http_dispatch::{HttpDispatchGate, HttpDrainState};

#[test]
fn http_dispatch_admission_ownership_and_refusal_do_not_allocate() {
    let gate = HttpDispatchGate::new(1);
    let selected = || Arc::clone(black_box(&gate));
    let streamed = || {
        let handoff = selected().try_reserve().unwrap();
        let upload = handoff.fork_upload();
        let downstream = handoff.first_polled();
        let upstream = downstream.fork();
        drop((upload, downstream, upstream));
    };
    streamed();
    assert_eq!(calls_of(streamed), 0, "upload and both response owners");
    assert_eq!(
        calls_of(|| drop(selected().try_reserve().unwrap())),
        0,
        "abandoned handoff"
    );
    gate.fence();
    assert_eq!(gate.state(), HttpDrainState::Drained);
    assert_eq!(calls_of(|| assert!(selected().try_reserve().is_none())), 0);
}
