//! What a take's report tells the store of the list the take leads: that
//! it is unproven where the replica's first take finds no row and proven
//! where it finds one, and that a later take turns nothing.

use super::*;
use crate::store::WorkerFacts;

/// A candidate alone over its lease, and its take of term 1.
fn taken() -> (Elector, TickOutcome) {
    let mut taker =
        Elector::alone("a@127.0.0.1:1", unhurried()).expect("the settings are in order");
    let tick = taker.tick(Instant::now()).expect("the take");
    assert_eq!(tick, TickOutcome::Acquired { term: 1 });
    (taker, tick)
}

/// The report of `taker`'s `tick` over `store`, as the loop makes it.
fn reported(taker: &Elector, tick: &TickOutcome, store: &MemoryStore) {
    super::super::report(
        taker,
        tick,
        store,
        &mut String::new(),
        &mut super::super::Streak::default(),
        &mut false,
    );
}

#[test]
fn a_first_take_bears_the_list_by_the_rows_it_finds_and_a_later_take_turns_nothing() {
    // A fresh run: its store holds no row.
    let (taker, tick) = taken();
    let fresh = MemoryStore::new();
    reported(&taker, &tick, &fresh);
    let now = Instant::now();
    assert_eq!((fresh.term(), fresh.list_unproven(now)), (1, true));
    // The replica's next take, over no row still: a lead given up and
    // taken again proved nothing.
    reported(&taker, &tick, &fresh);
    assert!(fresh.list_unproven(now));

    // A standby's store holds its leader's row at its first take.
    let (taker, tick) = taken();
    let standby = MemoryStore::new();
    standby.upsert(WorkerFacts {
        key: "http://w0:8000".to_owned(),
        engine: "http://w0:8000".to_owned(),
        incarnation: 1,
        models: vec!["model-a".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    });
    reported(&taker, &tick, &standby);
    let now = Instant::now();
    assert_eq!((standby.term(), standby.list_unproven(now)), (1, false));
}
