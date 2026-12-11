//! What a list's records allocate, pinned: a list whose workers share no
//! engine makes them in no allocation per worker. A separate executable, so
//! it can declare the counting allocator, and its count is the test
//! thread's own.

#![cfg(feature = "in-process")]

mod common;

use std::{alloc::System, sync::Arc};

use common::counting_alloc::{calls, Counting};
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{DecisionClock, PoolRecords},
};
use smg_worker::{identity::basic::Worker, test_support::ready_worker};

#[global_allocator]
static GLOBAL: Counting = Counting(System);

#[test]
fn a_lists_records_take_no_allocation_a_worker() {
    let mut document = PolicySpec::preset("power_of_two").expect("a preset of this build");
    document.generation = 1;
    let spec = AppliedSpec::validate(&document).expect("the preset validates");
    let clock = DecisionClock::new();
    let made = |n: usize| {
        let list: Vec<Arc<dyn Worker>> = (0..n)
            .map(|at| ready_worker(&format!("http://w{at}:8000"), "m"))
            .collect();
        let before = calls();
        let records = PoolRecords::new(&list, &spec, &clock);
        let made = calls() - before;
        drop(records);
        made
    };
    let (few, many) = (made(8), made(512));
    assert!(many < few + 32, "{few} calls at 8 workers, {many} at 512");
}
