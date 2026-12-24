#![cfg(feature = "runtime")]

#[path = "common/counting_alloc.rs"]
mod counting_alloc;

use std::{hint::black_box, sync::Arc};

use counting_alloc::calls_of;
use smg_worker::{
    connection::engine::NoConnector,
    http_dispatch::{HttpDispatch, HttpDrainState},
    identity::builder::BasicWorkerBuilder,
    registry::{RoutingSnapshot, WorkerRegistry},
};

#[test]
fn http_dispatch_admission_ownership_and_refusal_do_not_allocate() {
    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let worker = BasicWorkerBuilder::<NoConnector>::new("http://dispatch:8000").build();
    let id = registry.register(Arc::new(worker)).unwrap();
    let snapshot = registry.global_generation();
    let HttpDispatch::Tracked(gate) = snapshot.http_dispatch_at(0).unwrap() else {
        panic!("expected a tracked HTTP registration");
    };
    let selected = || Arc::clone(black_box(gate));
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
    registry.remove(&id).unwrap();
    assert_eq!(gate.state(), HttpDrainState::Drained);
    assert_eq!(calls_of(|| assert!(selected().try_reserve().is_none())), 0);
}
