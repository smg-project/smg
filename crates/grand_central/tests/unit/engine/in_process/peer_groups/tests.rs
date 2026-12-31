use std::cell::Cell;

use smg_worker::identity::builder::BasicWorkerBuilder;

use super::*;

#[test]
fn a_number_is_asked_for_and_taken_back_under_the_one_lock_of_the_writes() {
    let groups = PeerGroups::default();
    let asked = Cell::new(0);
    let alone = || {
        assert!(groups.writes.try_lock().is_none(), "no other write runs");
        asked.set(asked.get() + 1);
    };
    let worker = <BasicWorkerBuilder>::new("grpc://worker:9000").build();
    worker.set_status(WorkerStatus::Ready);
    let group = PeerGroup {
        identity: "0a".into(),
        inference_pool: None,
        domain: None,
        side: None,
        shadow_set: None,
    };
    let joined_as = |number: Option<u32>| {
        let number = || {
            alone();
            number
        };
        let of = || {
            alone();
            vec![group.clone()]
        };
        groups.join(&worker, number, of);
        groups.read().address(0).map(str::to_owned)
    };
    assert_eq!(joined_as(None), None, "a number taken back is not written");
    assert_eq!(joined_as(Some(0)).as_deref(), Some(worker.url()));
    groups.leave(0, alone);
    assert_eq!(groups.read().address(0), None);
    assert_eq!(asked.get(), 4);
}
