#![cfg(feature = "runtime")]

#[path = "common/counting_alloc.rs"]
mod counting_alloc;

use std::{hint::black_box, sync::Arc};

use counting_alloc::calls_of;
use smg_worker::{
    connection::engine::NoConnector,
    http_dispatch::HttpDispatch,
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    registry::{RoutingPool, RoutingSnapshot, WorkerRegistry},
};

#[test]
fn http_dispatch_admission_ownership_and_refusal_do_not_allocate() {
    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let worker: Arc<dyn Worker> =
        Arc::new(BasicWorkerBuilder::<NoConnector>::new("http://dispatch:8000").build());
    registry.register(Arc::clone(&worker)).unwrap();
    let snapshot = registry.global_generation();
    let pool = RoutingPool::HttpRegular;
    let selected = || {
        let position = snapshot
            .pool_member_index(pool)
            .unwrap()
            .position_of(snapshot.pool(pool), black_box(&worker))
            .unwrap();
        let HttpDispatch::Tracked(gate) = snapshot.http_dispatch_at(position).cloned().unwrap()
        else {
            panic!("expected a tracked HTTP registration");
        };
        gate
    };
    let check = |label: &str, operation: &dyn Fn()| {
        operation(); // Warm the address index and this path before counting.
        assert_eq!(calls_of(operation), 0, "{label}");
    };
    check("binding", &|| drop(black_box(selected())));
    check("upload and both response owners", &|| {
        let gate = selected();
        let handoff = Arc::clone(&gate).try_reserve().unwrap();
        let upload = handoff.fork();
        let downstream = handoff.first_polled();
        let upstream = downstream.fork();
        drop(black_box((upload, downstream, upstream, gate)));
    });
    check("abandoned handoff", &|| {
        let gate = selected();
        let handoff = Arc::clone(&gate).try_reserve().unwrap();
        drop(black_box((handoff, gate)));
    });
    #[cfg(feature = "test-util")]
    {
        smg_worker::test_support::fence_http(&registry, worker.url());
        assert_eq!(
            selected().state(),
            smg_worker::dispatch::DrainState::Drained
        );
        check("closed registration", &|| {
            let gate = selected();
            assert!(Arc::clone(&gate).try_reserve().is_none());
            drop(gate);
        });
    }
}
