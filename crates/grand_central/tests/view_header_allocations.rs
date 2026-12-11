//! What a request's view headers cost a decision in allocations: a request
//! that carries one to four headers its document's view lists allocates no
//! more than one that carries none. A separate executable, so it can declare
//! the counting allocator it reads.

#![cfg(feature = "in-process")]

mod common;

use std::{alloc::System, sync::Arc};

use common::counting_alloc::{calls, Counting};
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{HeaderRead, InProcess, LentList, ListCell, PlaceRequest, WorkerLists},
    tracking::{Outcome, Side, TransportClass},
};
use smg_worker::{identity::basic::Worker, test_support::ready_worker};

#[global_allocator]
static GLOBAL: Counting = Counting(System);

const MODEL: &str = "m";

/// The four headers the view lists, and a value of each.
const CARRIED: [(&str, &str); 4] = [
    ("x-tier", "gold"),
    ("x-team", "search"),
    ("x-region", "west"),
    ("x-canary", "on"),
];

/// Each decision is made whole, past a tried worker, so its request is made
/// and the view's headers are read. Counted a request at a time, after the
/// first ones sized the thread's scratch.
#[test]
fn one_to_four_view_headers_add_no_allocation_to_a_decision() {
    let mut document = PolicySpec::preset("round_robin").expect("a preset of this build");
    document.view.headers = CARRIED.map(|(name, _)| name.to_owned()).to_vec();
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
    let list: Arc<[Arc<dyn Worker>]> = (0..8)
        .map(|at| ready_worker(&format!("http://w{at}:8000"), MODEL))
        .collect();
    let cell = ListCell::default();
    let lent = LentList::of(&list, &cell);
    let first = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
    let tried = [engine.place(&first).expect("a worker of the list").id()];
    let allocations_of = |headers: &dyn HeaderRead| {
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
        request.tried = &tried;
        request.headers = headers;
        let before = calls();
        let mut placement = engine.place(&request).expect("a worker of the list");
        placement.sent(Side::Single);
        placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
        drop(placement);
        calls() - before
    };
    let one = [CARRIED[0]];
    let two = [CARRIED[0], CARRIED[1]];
    let three = [CARRIED[0], CARRIED[1], CARRIED[2]];
    let carried: [&dyn HeaderRead; 4] = [&one, &two, &three, &CARRIED];
    for _ in 0..64 {
        allocations_of(&());
        for headers in carried {
            allocations_of(headers);
        }
    }
    for _ in 0..256 {
        let none = allocations_of(&());
        for (count, headers) in (1..).zip(carried) {
            let some = allocations_of(headers);
            assert_eq!(some, none, "{count} listed headers against none");
        }
    }
}
