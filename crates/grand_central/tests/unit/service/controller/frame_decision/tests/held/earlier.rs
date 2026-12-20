//! A word of a lease on file that is told behind a later document ends its request's booking in
//! the lease's own document, while that document lives. The document in force never held it.

use super::*;
use crate::engine::framework::admission::{
    booked::tests::{on_workers, worker_on_reader},
    Admitted,
};

/// The admissions of the document in force, kept as a world keeps its document.
pub(super) fn admitted_in_force(store: &MemoryStore) -> Arc<Admitted> {
    store.with_snapshot(|world| {
        let admitted = world.spec().engine().admitted();
        Arc::clone(admitted.expect("an admission is on"))
    })
}

/// What `admitted` counts, a sum for each load limit, and how many of its requests stand booked
/// ahead of a send.
pub(super) fn own(admitted: &Admitted) -> (Vec<f64>, usize) {
    let loads = on_workers(admitted).0;
    let sums = loads.iter().map(|limit| limit.iter().sum()).collect();
    (sums, booked(admitted))
}

#[test]
fn each_word_of_a_single_filed_under_an_earlier_document_ends_its_booking_there() {
    let told = |word: &str| {
        let bed = holding();
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let lease = filed(&bed, 1, 1).expect("the store files the lease");
        let lease = lease.expect("a pick");
        let earlier = admitted_in_force(store);
        assert_eq!(own(&earlier), (vec![1.0], 1), "booked at its decision");
        store
            .apply(holding_under("round_robin", 2))
            .expect("above the first document");
        match word {
            "dispatch" => {
                let frame = a_dispatched(lease.id.0);
                lifecycle::dispatched(store, &hand, &frame, Instant::now())
                    .expect("the frame reads");
            }
            "release" => {
                let frame = a_released(lease.id.0);
                lifecycle::released(store, &hand, &frame).expect("the frame reads");
            }
            _ => {
                let frame = a_completed(lease.id.0, lease.booked);
                completed(store, &hand, &frame).expect("the frame reads");
            }
        }
        own(&earlier)
    };
    let ended = ["dispatch", "release", "end"].map(told);
    assert_eq!(ended, [(vec![0.0], 0), (vec![0.0], 0), (vec![0.0], 0)]);
}

#[test]
fn a_controller_word_behind_a_dropped_document_still_ends_its_booking() {
    let told = |word: &str| {
        let bed = holding();
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let lease = filed(&bed, 1, 1)
            .expect("the store files the lease")
            .expect("a pick");
        let (gone, on) = {
            let earlier = admitted_in_force(store);
            (Arc::downgrade(&earlier), worker_on_reader(&earlier, 0))
        };
        assert_eq!(on(), 1);
        store
            .apply(holding_under("round_robin", 2))
            .expect("gen 2 applies");
        store
            .apply(holding_under("round_robin", 3))
            .expect("gen 3 drops gen 1");
        assert_eq!(gone.strong_count(), 0, "gen 1 Admitted was dropped");
        match word {
            "dispatch" => {
                let frame = a_dispatched(lease.id.0);
                lifecycle::dispatched(store, &hand, &frame, Instant::now()).expect("frame reads");
            }
            "release" => {
                let frame = a_released(lease.id.0);
                lifecycle::released(store, &hand, &frame).expect("frame reads");
            }
            _ => {
                let frame = a_completed(lease.id.0, lease.booked);
                completed(store, &hand, &frame).expect("frame reads");
            }
        }
        on()
    };
    assert_eq!(["dispatch", "release", "end"].map(told), [0, 0, 0]);
}
