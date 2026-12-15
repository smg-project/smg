//! The store calls a stored turn costs, counted: a turn of sixteen items
//! persisted into a conversation over memory stores, behind a storage hook
//! that notes every operation it runs around. On a remote store each call is
//! at least one round trip, awaited before the next one starts, so the count
//! is what a non-streamed answer waits for. The calls of each operation and
//! one `RESULT` line are printed (`-- --nocapture`), and the total is pinned
//! as a ceiling: a change that adds a call the hook runs around fails here.
//! The hook layer passes three operations to the store without the hook, and
//! the count does not see them: `expire_response`, the sweep of unstored
//! records, and a `find_response_by_output_item` that finds nothing.
#![expect(
    clippy::expect_used,
    clippy::print_stderr,
    reason = "a test that stops on a broken setup and prints the counts it pins"
)]

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, PoisonError},
};

use async_trait::async_trait;
use openai_protocol::responses::ResponsesRequest;
use serde_json::{json, Value};
use smg_data_connector::{
    create_storage, BeforeHookResult, ExtraColumns, HistoryBackend, HookError, ListParams,
    NewConversation, RequestContext, ResponseId, SortOrder, StorageFactoryConfig, StorageHook,
    StorageOperation,
};
use smg_external_router::persistence_utils::persist_conversation_items;

/// The items of the turn: the request's one input and the response's outputs.
const TURN_ITEMS: usize = 16;

/// The most store calls one such turn may make, today's count: the response,
/// the conversation, then a create and a link for each item.
const STORE_CALLS_CEILING: usize = 2 + 2 * TURN_ITEMS;

/// Every operation the hooked stores ran, in order.
#[derive(Default)]
struct Calls(Mutex<Vec<StorageOperation>>);

impl Calls {
    fn ran(&self) -> Vec<StorageOperation> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

#[async_trait]
impl StorageHook for Calls {
    async fn before(
        &self,
        operation: StorageOperation,
        _context: Option<&RequestContext>,
        _payload: &Value,
    ) -> Result<BeforeHookResult, HookError> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(operation);
        Ok(BeforeHookResult::default())
    }

    async fn after(
        &self,
        _operation: StorageOperation,
        _context: Option<&RequestContext>,
        _payload: &Value,
        _result: &Value,
        extra: &ExtraColumns,
    ) -> Result<ExtraColumns, HookError> {
        Ok(extra.clone())
    }
}

/// A response of `outputs` short assistant messages.
fn response(outputs: usize) -> Value {
    let output: Vec<Value> = (0..outputs)
        .map(|i| {
            json!({
                "type": "message",
                "id": format!("msg_{i}"),
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": format!("part {i} of the answer"), "annotations": []}]
            })
        })
        .collect();
    json!({
        "id": "resp_turn",
        "object": "response",
        "model": "m",
        "status": "completed",
        "output": output
    })
}

/// The operations one persist of the turn ran, each into fresh stores; the
/// stored rows are checked, so a count cannot drop by leaving one out, and so
/// are the calls the hook noted before and after the persist, one on each of
/// the three stores, so a count cannot drop by a store the hook no longer
/// wraps.
async fn persist_one_turn() -> Vec<StorageOperation> {
    let calls = Arc::new(Calls::default());
    let stores = create_storage(StorageFactoryConfig {
        backend: &HistoryBackend::Memory,
        oracle: None,
        postgres: None,
        redis: None,
        memory: None,
        hook: Some(calls.clone()),
    })
    .await
    .expect("memory stores");
    let conversation = stores
        .conversation_storage
        .create_conversation(NewConversation::default())
        .await
        .expect("a conversation");
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "m",
        "input": "hi",
        "conversation": conversation.id.0,
    }))
    .expect("a request");
    let response = response(TURN_ITEMS - 1);

    let before = calls.ran().len();
    persist_conversation_items(
        stores.conversation_storage.clone(),
        stores.conversation_item_storage.clone(),
        stores.response_storage.clone(),
        &response,
        &request,
        None,
        None,
    )
    .await
    .expect("the turn is stored and linked");
    let persisted = calls.ran().split_off(before);

    let linked = stores
        .conversation_item_storage
        .list_items(
            &conversation.id,
            ListParams {
                limit: 100,
                order: SortOrder::Asc,
                after: None,
            },
        )
        .await
        .expect("the conversation's items");
    let ids: Vec<&str> = linked.iter().map(|item| item.id.0.as_str()).collect();
    let outputs: Vec<String> = (0..TURN_ITEMS - 1).map(|i| format!("msg_{i}")).collect();
    assert_eq!(ids.len(), TURN_ITEMS, "items linked: {ids:?}");
    assert_eq!(linked[0].role.as_deref(), Some("user"));
    assert_eq!(ids[1..], outputs, "the outputs linked in their order");
    assert!(stores
        .response_storage
        .get_response(&ResponseId::from("resp_turn"))
        .await
        .expect("the response read back")
        .is_some());
    let ran = calls.ran();
    assert_eq!(
        ran[..before],
        [StorageOperation::CreateConversation],
        "the hook notes the conversation store's calls"
    );
    assert_eq!(
        ran[before + persisted.len()..],
        [StorageOperation::ListItems, StorageOperation::GetResponse],
        "the hook notes the item and response stores' calls"
    );
    persisted
}

/// Persisting a turn of sixteen items into a conversation makes at most 34
/// store calls: the response, the conversation, and a create and a link for
/// each item, one awaited after the other. Counted three times, each into
/// fresh stores, the spread printed beside the count.
#[tokio::test]
async fn persisting_a_turn_of_sixteen_items_makes_at_most_thirty_four_store_calls() {
    let mut counts = Vec::new();
    let mut by_operation = BTreeMap::new();
    for _ in 0..3 {
        let persisted = persist_one_turn().await;
        // The calls by operation are kept from the run with the most calls.
        if persisted.len() >= counts.iter().copied().max().unwrap_or_default() {
            by_operation.clear();
            for operation in &persisted {
                *by_operation
                    .entry(format!("{operation:?}"))
                    .or_insert(0usize) += 1;
            }
        }
        counts.push(persisted.len());
    }
    let fewest = counts.iter().copied().min().unwrap_or_default();
    let most = counts.iter().copied().max().unwrap_or_default();
    eprintln!("store calls of a stored turn of {TURN_ITEMS} items, by operation: {by_operation:?}");
    eprintln!(
        "RESULT metric=stored_turn_store_calls value={most} unit=calls spread={}",
        most - fewest
    );
    assert!(
        most <= STORE_CALLS_CEILING,
        "store calls of a stored turn of {TURN_ITEMS} items: {most}, above the ceiling of {STORE_CALLS_CEILING} ({by_operation:?})"
    );
}
