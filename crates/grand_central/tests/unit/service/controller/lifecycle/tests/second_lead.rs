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
            frame_loads::tests::silent,
            replication::election::taken,
        },
        proto::{self, completed::Class},
    },
    store::{Hand, MemoryStore},
    worker_host::{Members, Objects},
};

fn replica() -> (Arc<MemoryStore>, Arc<Objects<Members>>) {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    assert!(
        tells(&store, &objects, silent()),
        "the store's first word is kept"
    );
    (store, objects)
}

fn leads(store: &MemoryStore, term: u64) {
    assert!(taken(store, term, true), "the log follows no term yet");
}

fn passes(objects: &Objects<Members>, worker: WorkerId) -> bool {
    let object = objects.object_of(worker).expect("the worker's object");
    object.routing_state().can_execute
}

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

#[test]
fn a_breaker_opened_in_an_earlier_lead_stays_open_at_the_next() {
    let (store, objects) = replica();
    leads(&store, 1);
    let worker = held_back(&store, &objects);
    leads(&store, 3);
    assert!(!passes(&objects, worker), "its own breaker stays open");
}

#[test]
fn a_breaker_opened_before_a_restore_stays_open_at_the_next_lead() {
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
        !passes(&firsts, worker),
        "its own breaker stays open through the restore"
    );
}
