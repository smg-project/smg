//! What a link of an item into a conversation asks of the allocator in the
//! memory store, pinned by its calls, so the next change that copies the
//! conversation id for a map that already holds it fails a test rather than
//! moving a number nobody reads. A separate executable, so it can declare the
//! counting allocator the pin needs.

#![expect(
    clippy::expect_used,
    clippy::print_stderr,
    reason = "a test that stops on a broken setup and prints the counts it pins"
)]

// By path: `common` itself is the relay of the opt-in store tests, which this
// executable does not need.
#[path = "common/counting_alloc.rs"]
mod counting_alloc;

use chrono::Utc;
use counting_alloc::{allocations_during, Counting};
use data_connector::{
    ConversationId, ConversationItemStorage, MemoryConversationItemStorage, NewConversationItem,
};
use tokio::runtime::Runtime;

#[global_allocator]
static GLOBAL: Counting = Counting;

/// The items one conversation takes in a row.
const LINKS: usize = 8;

/// The allocation calls of each link of `LINKS` new items into one
/// conversation, in order, without what the runtime asks for itself; printed
/// for the Numbers table.
fn calls_of_each_link(runtime: &Runtime) -> Vec<usize> {
    let store = MemoryConversationItemStorage::new();
    let conversation = ConversationId::new();
    let added_at = Utc::now();
    let ((), runtime_own) = allocations_during(|| runtime.block_on(async {}));

    let calls: Vec<usize> = (0..LINKS)
        .map(|_| {
            let item = runtime
                .block_on(store.create_item(NewConversationItem {
                    id: None,
                    response_id: None,
                    item_type: "message".to_string(),
                    role: Some("user".to_string()),
                    content: serde_json::Value::Null,
                    status: Some("completed".to_string()),
                    tenant: None,
                }))
                .expect("the memory store takes an item");
            let (linked, calls) = allocations_during(|| {
                runtime.block_on(store.link_item(&conversation, &item.id, added_at))
            });
            linked.expect("the memory store links an item it holds");
            calls - runtime_own
        })
        .collect();
    eprintln!("allocation calls of {LINKS} links into one conversation, in order: {calls:?}");
    calls
}

/// A link writes the item into the two orders of its conversation (its
/// ordered links and their reverse index, under one map entry) and the
/// conversation into the set of the item. Behind the first link of a
/// conversation the map holds the conversation, so a link copies the
/// conversation id once, for that set: with the four copies of the item id the
/// two orders keep, the key and the table of the set and the boxed future of
/// the call, that is eight calls. A copy of the conversation id for a lookup
/// of a conversation the map holds asks more.
#[test]
fn a_link_copies_the_conversation_id_for_no_map_that_holds_it() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("a current-thread runtime");
    let calls = calls_of_each_link(&runtime);
    // The cheapest behind the first: a link at which a map grows asks more,
    // and not every link is one.
    let cheapest = calls
        .iter()
        .skip(1)
        .copied()
        .min()
        .expect("more than one link");
    assert!(
        cheapest <= 8,
        "the cheapest link behind the first of a conversation asked {cheapest} allocation calls: more than its eight"
    );
}
