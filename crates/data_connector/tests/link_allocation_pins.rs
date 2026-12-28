#![expect(
    clippy::expect_used,
    clippy::print_stderr,
    reason = "a test that stops on a broken setup and prints the counts it pins"
)]

// `common` is the relay of the opt-in store tests, which this executable does not need.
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

const LINKS: usize = 8;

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
