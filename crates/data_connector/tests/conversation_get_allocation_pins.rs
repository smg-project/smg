//! What a get of a conversation asks of the allocator in the memory store,
//! pinned by its calls, so the next change that copies the conversation id for
//! a map that already holds it fails a test rather than moving a number nobody
//! reads. A separate executable, so it can declare the counting allocator the
//! pin needs.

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
use data_connector::{ConversationStorage, MemoryConversationStorage, NewConversation};
use tokio::runtime::Runtime;

#[global_allocator]
static GLOBAL: Counting = Counting;

/// The gets one conversation takes in a row.
const GETS: usize = 8;

/// The allocation calls of each of `GETS` gets of one stored conversation, in
/// order, without what the runtime asks for itself; printed for the Numbers
/// table.
fn calls_of_each_get(runtime: &Runtime) -> Vec<usize> {
    let store = MemoryConversationStorage::new();
    let stored = runtime
        .block_on(store.create_conversation(NewConversation::default()))
        .expect("the memory store takes a conversation");
    let ((), runtime_own) = allocations_during(|| runtime.block_on(async {}));

    let calls: Vec<usize> = (0..GETS)
        .map(|_| {
            let (read, calls) =
                allocations_during(|| runtime.block_on(store.get_conversation(&stored.id)));
            assert_eq!(read.expect("a get").as_ref(), Some(&stored));
            calls - runtime_own
        })
        .collect();
    eprintln!("allocation calls of {GETS} gets of one conversation, in order: {calls:?}");
    calls
}

/// A get answers a copy of the conversation and, as a read is a use, queues
/// its id again for the retention order: the id of the answer, the id of the
/// queue entry and the boxed future of the call are three calls. A second copy
/// of the id for the map of the order, which holds it already, asks one more.
#[test]
fn a_get_copies_the_conversation_id_for_no_map_that_holds_it() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("a current-thread runtime");
    let calls = calls_of_each_get(&runtime);
    // The cheapest: a get at which the queue of the order grows asks more, and
    // not every get is one.
    let cheapest = calls.iter().copied().min().expect("at least one get");
    assert!(
        cheapest <= 3,
        "the cheapest get of a conversation asked {cheapest} allocation calls: more than its three"
    );
}
