#![expect(
    clippy::expect_used,
    clippy::print_stderr,
    reason = "a test that stops on a broken setup and prints the counts it pins"
)]

// By path: `common` itself is the relay of the opt-in store tests, which this
// executable does not need.
#[path = "common/counting_alloc.rs"]
mod counting_alloc;

use counting_alloc::{allocations_during, Counting};
use data_connector::{MemoryResponseStorage, ResponseId, ResponseStorage, StoredResponse};
use tokio::runtime::Runtime;

#[global_allocator]
static GLOBAL: Counting = Counting;

const LONGEST_CHAIN: usize = 100;

fn chain_of(runtime: &Runtime, hops: usize) -> (MemoryResponseStorage, ResponseId) {
    let store = MemoryResponseStorage::new();
    let mut newest = None;
    for _ in 0..hops {
        let id = runtime
            .block_on(store.store_response(StoredResponse::new(newest.take())))
            .expect("the memory store takes a response");
        newest = Some(id);
    }
    (store, newest.expect("a chain holds at least one response"))
}

fn calls_of_a_read(runtime: &Runtime, hops: usize) -> (usize, usize) {
    let (store, newest) = chain_of(runtime, hops);
    let warm = runtime
        .block_on(store.get_response_chain(&newest, Some(hops)))
        .expect("a chain read");
    assert_eq!(warm.responses.len(), hops);
    let ((), runtime_own) = allocations_during(|| runtime.block_on(async {}));

    let (whole, whole_calls) =
        allocations_during(|| runtime.block_on(store.get_response_chain(&newest, Some(hops))));
    assert_eq!(whole.expect("a whole chain read").responses.len(), hops);
    let (scoped, scoped_calls) =
        allocations_during(|| runtime.block_on(store.get_response_chain_for(&newest, None)));
    assert_eq!(scoped.expect("a scoped chain read").responses.len(), hops);

    let (whole_calls, scoped_calls) = (whole_calls - runtime_own, scoped_calls - runtime_own);
    eprintln!(
        "allocation calls of one chain read at chain length {hops}: the whole chain {whole_calls}, the scoped chain {scoped_calls}"
    );
    (whole_calls, scoped_calls)
}

#[test]
fn a_chain_read_copies_no_id_at_a_hop() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("a current-thread runtime");
    calls_of_a_read(&runtime, 1);
    calls_of_a_read(&runtime, 10);

    let (whole, scoped) = calls_of_a_read(&runtime, LONGEST_CHAIN);
    assert!(
        whole < LONGEST_CHAIN,
        "a whole chain read of {LONGEST_CHAIN} responses asked {whole} allocation calls: one a hop or more"
    );
    assert!(
        scoped < LONGEST_CHAIN,
        "a scoped chain read of {LONGEST_CHAIN} responses asked {scoped} allocation calls: one a hop or more"
    );
}
