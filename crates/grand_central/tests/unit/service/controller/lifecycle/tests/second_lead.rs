//! What a replica that led before carries into its next lead on its
//! worker objects. The table of what a new leader does not keep says each
//! circuit breaker starts closed, so a worker held back is tried again.

use std::{sync::Arc, time::Instant};

use smg_worker::health::circuit_breaker::CircuitBreakerConfig;

use super::{
    super::{dispatched, tells},
    a_completed, a_dispatched, completed, counting, issued_on, state, A, COUNTED,
};
use crate::{
    engine::view::{Role, WireModes, WorkerId},
    service::{
        controller::{
            decision_slots::tests::{holder, ready},
            replication::election::taken,
        },
        proto::{self, completed::Class},
    },
    store::{Hand, MemoryStore},
    worker_host::{Members, Objects},
};

/// A replica's store under the controller's word over its worker objects.
fn replica() -> (Arc<MemoryStore>, Arc<Objects<Members>>) {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    assert!(tells(&store, &objects), "the store's first word is kept");
    (store, objects)
}

/// Takes the lead under `term` through the election's take.
fn leads(store: &MemoryStore, term: u64) {
    assert!(taken(store, term, true), "the log follows no term yet");
}

/// Whether the breaker of `worker`'s object lets a request pass.
fn passes(objects: &Objects<Members>, worker: WorkerId) -> bool {
    let object = objects.object_of(worker).expect("the worker's object");
    object.routing_state().can_execute
}

/// A ready worker on `store`, with enough requests the controller placed
/// on it failing in a row to open its breaker.
fn held_back(store: &MemoryStore, objects: &Objects<Members>) -> WorkerId {
    let worker = ready(store, objects, "a", COUNTED, Role::Single, WireModes::HTTP);
    drop(counting(store, 1));
    let open = u64::from(CircuitBreakerConfig::DEFAULT.failure_threshold);
    for id in 1..=open {
        let t0 = Instant::now();
        issued_on(store, id, 1, worker, t0);
        let hand = Hand::new(A);
        dispatched(store, &hand, &a_dispatched(id), t0).expect("the frame reads");
        let frame = proto::Completed {
            status: 500,
            class: Class::ServerError.into(),
            ..a_completed(id, worker)
        };
        completed(store, &hand, &frame).expect("the frame reads");
        assert_eq!(state(store, A, id), None, "the lease {id} ended");
    }
    assert!(!passes(objects, worker), "{open} failures in a row");
    worker
}

/// A replica gives its lead up and takes it again, with no other leader
/// between: the worker it held back is tried again.
#[test]
#[ignore = "finding: a replica that leads again keeps the breaker it opened in its earlier lead"]
fn a_breaker_opened_in_an_earlier_lead_starts_closed_at_the_next() {
    let (store, objects) = replica();
    leads(&store, 1);
    let worker = held_back(&store, &objects);
    leads(&store, 3);
    assert!(passes(&objects, worker), "a breaker of the earlier lead");
}

/// A replica leads, a standby copies its list and takes over, and the
/// first replica lays that leader's whole cut before it leads again.
/// Both leaders start with the worker's breaker closed.
#[test]
#[ignore = "finding: a restore keeps the breaker a replica opened in its earlier lead"]
fn a_breaker_opened_before_a_restore_starts_closed_at_the_next_lead() {
    let (first, firsts) = replica();
    leads(&first, 1);
    let worker = held_back(&first, &firsts);

    let (second, seconds) = replica();
    assert!(seconds.restore_from(&second, firsts.checkpoint(&first)));
    leads(&second, 2);
    assert!(
        passes(&seconds, worker),
        "the standby's breaker starts closed"
    );

    assert!(firsts.restore_from(&first, seconds.checkpoint(&second)));
    leads(&first, 3);
    assert!(
        passes(&firsts, worker),
        "a breaker kept through the restore"
    );
}
