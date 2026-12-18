//! What a request's view headers cost a decision in allocations, against the
//! same decision under a view that lists no header: none for up to four
//! listed headers, one call for five to eight. A separate executable, so it
//! can declare the counting allocator it reads.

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

const LISTED: [&str; 8] = [
    "x-tier", "x-team", "x-region", "x-canary", "x-zone", "x-plan", "x-lane", "x-shard",
];

/// Headers the view does not list, carried in place of listed ones.
const UNLISTED: [&str; 8] = [
    "x-other-0",
    "x-other-1",
    "x-other-2",
    "x-other-3",
    "x-other-4",
    "x-other-5",
    "x-other-6",
    "x-other-7",
];

/// Allocation calls beyond a decision under a view listing no header, by listed headers carried.
const ADDED_BY_LISTED_COUNT: [usize; 9] = [0, 0, 0, 0, 0, 1, 1, 1, 1];

/// Listed view headers add the table's allocations to a decision.
#[test]
fn listed_view_headers_add_allocations_to_a_decision_as_the_table_states() {
    let engine_listing = |listed: &[&str]| -> &'static InProcess {
        let mut document = PolicySpec::preset("round_robin").expect("a preset of this build");
        document.view.headers = listed.iter().map(|&name| name.to_owned()).collect();
        let spec = AppliedSpec::validate(&document).expect("the document validates");
        Box::leak(Box::new(InProcess::new(spec)))
    };
    let listing_none = engine_listing(&[]);
    let listing_all = engine_listing(&LISTED);
    let list: Arc<[Arc<dyn Worker>]> = (0..8)
        .map(|at| ready_worker(&format!("http://w{at}:8000"), MODEL))
        .collect();
    let cell = ListCell::default();
    let lent = LentList::of(&list, &cell);
    let first = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
    let tried = [listing_all
        .place(&first)
        .expect("a worker of the list")
        .id()];
    let allocations_of = |engine: &'static InProcess, headers: &dyn HeaderRead| {
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
        request.tried = &tried;
        request.headers = headers;
        let decide = || {
            let before = calls();
            let mut placement = engine.place(&request).expect("a worker of the list");
            placement.sent(Side::Single);
            placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
            drop(placement);
            calls() - before
        };
        // The first decision after a change of engine reads that engine's
        // document into the thread's kept slot anew, an allocation of its own.
        decide();
        decide()
    };
    let carried: [[(&str, &str); 8]; 9] = std::array::from_fn(|count| {
        std::array::from_fn(|at| (if at < count { LISTED[at] } else { UNLISTED[at] }, "v"))
    });
    for _ in 0..64 {
        allocations_of(listing_none, &carried[0]);
        for headers in &carried {
            allocations_of(listing_all, headers);
        }
    }
    for _ in 0..256 {
        let unlisted = allocations_of(listing_none, &carried[0]);
        for (count, headers) in carried.iter().enumerate() {
            let listed = allocations_of(listing_all, headers);
            let expected = unlisted + ADDED_BY_LISTED_COUNT[count];
            assert_eq!(listed, expected, "{count} listed headers");
        }
    }
}
