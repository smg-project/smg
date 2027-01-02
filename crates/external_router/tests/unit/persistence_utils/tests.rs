use chrono::Utc;

use super::*;

fn stored_item(item_type: &str, content: Value) -> ConversationItem {
    ConversationItem {
        id: ConversationItemId::from("ig_replay_1"),
        response_id: None,
        item_type: item_type.to_string(),
        role: None,
        content,
        status: Some("completed".to_string()),
        created_at: Utc::now(),
        tenant: None,
    }
}

#[test]
fn item_to_json_restores_top_level_fields_for_whole_item_store() {
    let stored = stored_item(
        "image_generation_call",
        json!({
            "id": "ig_replay_1",
            "type": "image_generation_call",
            "status": "completed",
            "revised_prompt": "cat",
        }),
    );

    let serialized = item_to_json(stored);
    assert_eq!(serialized["type"], json!("image_generation_call"));
    assert_eq!(serialized["revised_prompt"], json!("cat"));
    assert!(
        serialized.get("content").is_none(),
        "non-message whole-item store must hoist top-level fields, not \
             nest the original item under `content`: {serialized}"
    );
}

#[test]
fn item_to_json_falls_back_to_legacy_content_wrap_for_array_content() {
    let stored = stored_item("image_generation_call", json!([]));
    let serialized = item_to_json(stored);
    assert_eq!(serialized["content"], json!([]));
}

#[test]
fn replayed_image_generation_input_item_is_stored_whole() {
    let input_item = json!({
        "id": "ig_replay_1",
        "type": "image_generation_call",
        "status": "completed",
        "revised_prompt": "cat",
    });

    let new_item = item_to_new_conversation_item(input_item, None, /* is_input */ true, None);
    assert_eq!(new_item.item_type, "image_generation_call");
    assert_eq!(
        new_item
            .content
            .get("revised_prompt")
            .and_then(|v| v.as_str()),
        Some("cat"),
    );
    assert_eq!(
        new_item.content.get("type").and_then(|v| v.as_str()),
        Some("image_generation_call"),
    );
}

#[test]
fn replayed_message_input_item_still_extracts_content() {
    let input_item = json!({
        "id": "msg_1",
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "hi"}],
        "status": "completed",
    });

    let new_item = item_to_new_conversation_item(input_item, None, /* is_input */ true, None);
    assert_eq!(new_item.item_type, "message");
    assert_eq!(
        new_item.content,
        json!([{"type": "input_text", "text": "hi"}])
    );
}

#[test]
fn item_to_json_writes_the_same_bytes_for_every_content_shape() {
    let item = |id: &str, item_type: &str, role: Option<&str>, content: Value| ConversationItem {
        id: ConversationItemId::from(id),
        response_id: None,
        item_type: item_type.to_string(),
        role: role.map(str::to_string),
        content,
        status: Some("completed".to_string()),
        created_at: Utc::now(),
        tenant: None,
    };
    let cases = [
        (
            item(
                "mcp_1",
                "mcp_call",
                None,
                json!({
                    "server_label": "s", "name": "n", "arguments": "{}", "output": "o", "extra": 1
                }),
            ),
            r#"{"id":"mcp_1","type":"mcp_call","name":"n","arguments":"{}","output":"o","server_label":"s","status":"completed"}"#,
        ),
        (
            item(
                "msg_1",
                "message",
                Some("user"),
                json!({"content": [{"type": "input_text", "text": "hi"}], "phase": "commentary"}),
            ),
            r#"{"id":"msg_1","type":"message","role":"user","content":[{"type":"input_text","text":"hi"}],"phase":"commentary","status":"completed"}"#,
        ),
        (
            item(
                "msg_2",
                "message",
                Some("assistant"),
                json!([{"type": "output_text", "text": "hello", "annotations": []}]),
            ),
            r#"{"id":"msg_2","type":"message","role":"assistant","content":[{"type":"output_text","text":"hello","annotations":[]}],"status":"completed"}"#,
        ),
        (
            item(
                "ig_1",
                "image_generation_call",
                None,
                json!({
                    "id": "ig_1", "type": "image_generation_call", "status": "completed",
                    "revised_prompt": "cat", "result": null
                }),
            ),
            r#"{"id":"ig_1","type":"image_generation_call","revised_prompt":"cat","result":null,"status":"completed"}"#,
        ),
        (
            item("ws_1", "web_search_call", None, json!([])),
            r#"{"id":"ws_1","type":"web_search_call","content":[],"status":"completed"}"#,
        ),
    ];
    for (item, expected) in cases {
        let written = serde_json::to_string(&item_to_json(item)).unwrap();
        assert_eq!(written, expected);
    }
}

#[tokio::test]
async fn persisted_items_store_the_same_bytes_for_every_shape() {
    use smg_data_connector::{
        ListParams, MemoryConversationItemStorage, MemoryConversationStorage,
        MemoryResponseStorage, NewConversation, SortOrder,
    };

    let conversations: Arc<dyn ConversationStorage> = Arc::new(MemoryConversationStorage::new());
    let items: Arc<dyn ConversationItemStorage> = Arc::new(MemoryConversationItemStorage::new());
    let responses: Arc<dyn ResponseStorage> = Arc::new(MemoryResponseStorage::new());
    let conversation = conversations
        .create_conversation(NewConversation::default())
        .await
        .unwrap();
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "m",
        "input": "hi",
        "conversation": conversation.id.0,
    }))
    .unwrap();
    let response = json!({
        "id": "resp_bytes",
        "object": "response",
        "model": "m",
        "status": "completed",
        "output": [
            {
                "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "f",
                "arguments": "{\"a\":1}", "status": "completed"
            },
            {
                "type": "message", "id": "msg_p", "role": "assistant", "status": "completed",
                "phase": "commentary",
                "content": [{"type": "output_text", "text": "thinking", "annotations": []}]
            },
            {
                "type": "message", "id": "msg_f", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": "hello", "annotations": []}]
            }
        ]
    });
    persist_conversation_items(
        conversations,
        items.clone(),
        responses,
        &response,
        &request,
        None,
        None,
    )
    .await
    .unwrap();

    let stored = items
        .list_items(
            &conversation.id,
            ListParams {
                limit: 20,
                order: SortOrder::Asc,
                after: None,
            },
        )
        .await
        .unwrap();
    let contents: Vec<String> = stored
        .iter()
        .map(|item| serde_json::to_string(&item.content).unwrap())
        .collect();
    assert_eq!(
        contents,
        [
            r#"[{"type":"input_text","text":"hi"}]"#,
            r#"{"type":"function_call","id":"fc_1","call_id":"call_1","name":"f","arguments":"{\"a\":1}","status":"completed"}"#,
            r#"{"content":[{"type":"output_text","text":"thinking","annotations":[]}],"phase":"commentary"}"#,
            r#"[{"type":"output_text","text":"hello","annotations":[]}]"#,
        ]
    );
    let answered: Vec<String> = stored
        .into_iter()
        .skip(1)
        .map(|item| serde_json::to_string(&item_to_json(item)).unwrap())
        .collect();
    assert_eq!(
        answered,
        [
            r#"{"id":"fc_1","type":"function_call","call_id":"call_1","name":"f","arguments":"{\"a\":1}","status":"completed"}"#,
            r#"{"id":"msg_p","type":"message","role":"assistant","content":[{"type":"output_text","text":"thinking","annotations":[]}],"phase":"commentary","status":"completed"}"#,
            r#"{"id":"msg_f","type":"message","role":"assistant","content":[{"type":"output_text","text":"hello","annotations":[]}],"status":"completed"}"#,
        ]
    );
}

#[tokio::test]
async fn an_echoed_id_held_by_another_tenant_is_refused_before_the_link() {
    use smg_data_connector::{ListParams, MemoryConversationItemStorage, SortOrder};

    let items: Arc<dyn ConversationItemStorage> = Arc::new(MemoryConversationItemStorage::new());
    let echoed = |tenant: &str| NewConversationItem {
        id: Some(ConversationItemId::from("msg_theirs")),
        response_id: None,
        item_type: "message".to_string(),
        role: Some("user".to_string()),
        content: json!([{"type": "input_text", "text": tenant}]),
        status: None,
        tenant: Some(tenant.to_string()),
    };
    items.create_item(echoed("tenant-a")).await.unwrap();
    let conversation = ConversationId::from("conv_b");

    let err = create_and_link_item(&items, Some(&conversation), echoed("tenant-b"), Utc::now())
        .await
        .unwrap_err();
    assert!(err.contains("held by another tenant"), "{err}");
    let linked = items
        .list_items(
            &conversation,
            ListParams {
                limit: 20,
                order: SortOrder::Asc,
                after: None,
            },
        )
        .await
        .unwrap();
    assert!(linked.is_empty(), "nothing is linked: {linked:?}");

    create_and_link_item(&items, Some(&conversation), echoed("tenant-a"), Utc::now())
        .await
        .unwrap();
}

#[tokio::test]
async fn a_record_that_holds_this_runs_result_is_linked_and_a_close_from_elsewhere_is_not() {
    use smg_data_connector::{
        ListParams, MemoryConversationItemStorage, MemoryConversationStorage,
        MemoryResponseStorage, NewConversation, SortOrder,
    };

    let conversations: Arc<dyn ConversationStorage> = Arc::new(MemoryConversationStorage::new());
    let items: Arc<dyn ConversationItemStorage> = Arc::new(MemoryConversationItemStorage::new());
    let responses: Arc<dyn ResponseStorage> = Arc::new(MemoryResponseStorage::new());
    let conversation = conversations
        .create_conversation(NewConversation::default())
        .await
        .unwrap();
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "m",
        "input": "hi",
        "background": true,
        "conversation": conversation.id.0,
    }))
    .unwrap();
    let result = |id: &str, status: &str, items: &[&str]| {
        let output: Vec<Value> = items
            .iter()
            .map(|item| {
                json!({
                    "type": "message",
                    "id": item,
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "hello", "annotations": []}]
                })
            })
            .collect();
        json!({
            "id": id,
            "object": "response",
            "model": "m",
            "status": status,
            "background": true,
            "output": output
        })
    };
    for (id, status, items) in [
        ("resp_own", "completed", &["msg_own"][..]),
        ("resp_bare", "completed", &[]),
        ("resp_failed_own", "failed", &["msg_failed"]),
        ("resp_cancelled", "cancelled", &["msg_own"]),
        ("resp_other_status", "completed", &["msg_own"]),
        ("resp_other_items", "completed", &["msg_theirs"]),
        ("resp_failed_bare", "failed", &[]),
    ] {
        let mut stored = build_stored_response(result(id, status, items), &request);
        stored.id = ResponseId::from(id);
        responses.store_response(stored).await.unwrap();
    }
    let linked = |id: &'static str| {
        let items = items.clone();
        let conversation_id = conversation.id.clone();
        async move {
            items
                .list_items(
                    &conversation_id,
                    ListParams {
                        limit: 20,
                        order: SortOrder::Asc,
                        after: None,
                    },
                )
                .await
                .unwrap()
                .into_iter()
                .filter(|item| item.response_id.as_deref() == Some(id))
                .count()
        }
    };
    let persist = |id: &'static str, status: &'static str, output: &'static [&'static str]| {
        let (conversations, items, responses) =
            (conversations.clone(), items.clone(), responses.clone());
        let request = request.clone();
        async move {
            persist_conversation_items_if_open(
                conversations,
                items,
                responses,
                &result(id, status, output),
                &request,
                None,
                None,
            )
            .await
            .unwrap()
        }
    };

    assert!(
        persist("resp_own", "completed", &["msg_own"]).await,
        "the record holds this run's result: stored"
    );
    assert_eq!(
        linked("resp_own").await,
        2,
        "the input and the output are linked"
    );
    assert!(
        persist("resp_bare", "completed", &[]).await,
        "a result without output items is still this run's"
    );
    assert_eq!(linked("resp_bare").await, 1, "the input is linked");
    assert!(
        persist("resp_failed_own", "failed", &["msg_failed"]).await,
        "the run's own failed object, with its items, is this run's write"
    );
    assert_eq!(linked("resp_failed_own").await, 2);
    for (id, status, items, why) in [
        (
            "resp_cancelled",
            "completed",
            &["msg_own"][..],
            "a cancel from elsewhere refuses the result",
        ),
        (
            "resp_other_status",
            "incomplete",
            &["msg_own"],
            "another status is not this write",
        ),
        (
            "resp_other_items",
            "completed",
            &["msg_own"],
            "other output items are not this write",
        ),
        (
            "resp_failed_bare",
            "failed",
            &[],
            "a failed object without items could be a failure written elsewhere",
        ),
    ] {
        assert!(!persist(id, status, items).await, "{why}");
        assert_eq!(linked(id).await, 0, "{why}");
    }
    assert!(is_result_status("completed") && is_result_status("incomplete"));
    assert!(!is_result_status("cancelled") && !is_result_status("failed"));
}

#[tokio::test]
async fn persisting_a_turn_links_all_items_in_one_batch_call() {
    use std::sync::{Mutex, PoisonError};

    use async_trait::async_trait;
    use smg_data_connector::{
        create_storage, BeforeHookResult, ExtraColumns, HistoryBackend, HookError, ListParams,
        NewConversation, RequestContext, SortOrder, StorageFactoryConfig, StorageHook,
        StorageOperation,
    };

    #[derive(Default)]
    struct RecordedOps(Mutex<Vec<(StorageOperation, Value)>>);

    impl RecordedOps {
        fn take(&self) -> Vec<(StorageOperation, Value)> {
            std::mem::take(&mut *self.0.lock().unwrap_or_else(PoisonError::into_inner))
        }
    }

    #[async_trait]
    impl StorageHook for RecordedOps {
        async fn before(
            &self,
            operation: StorageOperation,
            _context: Option<&RequestContext>,
            payload: &Value,
        ) -> Result<BeforeHookResult, HookError> {
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((operation, payload.clone()));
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

    let ops = Arc::new(RecordedOps::default());
    let stores = create_storage(StorageFactoryConfig {
        backend: &HistoryBackend::Memory,
        oracle: None,
        postgres: None,
        redis: None,
        memory: None,
        hook: Some(ops.clone()),
    })
    .await
    .unwrap();
    let conversation = stores
        .conversation_storage
        .create_conversation(NewConversation::default())
        .await
        .unwrap();
    let _ = ops.take();

    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "m",
        "input": "hi",
        "conversation": conversation.id.0,
    }))
    .unwrap();
    let output_ids_in_order = ["msg_z", "msg_m", "msg_a"];
    let response = json!({
        "id": "resp_batch",
        "object": "response",
        "model": "m",
        "status": "completed",
        "output": output_ids_in_order.iter().enumerate().map(|(i, id)| json!({
            "type": "message",
            "id": id,
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": format!("part {i}"), "annotations": []}]
        })).collect::<Vec<_>>(),
    });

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
    .unwrap();

    let recorded = ops.take();
    let recorded_ops: Vec<StorageOperation> = recorded.iter().map(|(op, _)| *op).collect();
    assert_eq!(
        recorded_ops,
        vec![
            StorageOperation::StoreResponse,
            StorageOperation::GetConversation,
            StorageOperation::CreateItem,
            StorageOperation::CreateItem,
            StorageOperation::CreateItem,
            StorageOperation::CreateItem,
            StorageOperation::LinkItems,
        ]
    );
    let link_payload = &recorded[6].1;
    assert_eq!(link_payload["conversation_id"], json!(conversation.id.0));
    assert_eq!(link_payload["items_count"], json!(4));
    let link_entries = link_payload["items"].as_array().expect("items array");
    assert_eq!(link_entries.len(), 4);
    let payload_output_ids: Vec<&str> = link_entries[1..]
        .iter()
        .map(|entry| entry["item_id"].as_str().unwrap())
        .collect();
    assert_eq!(payload_output_ids, output_ids_in_order);
    let stamps: Vec<DateTime<Utc>> = link_entries
        .iter()
        .map(|entry| serde_json::from_value(entry["added_at"].clone()).unwrap())
        .collect();
    for pair in stamps.windows(2) {
        assert!(
            pair[0] < pair[1],
            "stamps must strictly increase: {stamps:?}"
        );
    }

    let linked = stores
        .conversation_item_storage
        .list_items(
            &conversation.id,
            ListParams {
                limit: 20,
                order: SortOrder::Asc,
                after: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(linked.len(), 4);
    assert_eq!(linked[0].role.as_deref(), Some("user"));
    let output_ids: Vec<&str> = linked[1..].iter().map(|i| i.id.0.as_str()).collect();
    assert_eq!(output_ids, output_ids_in_order);

    let _ = ops.take();
    let empty_request: ResponsesRequest = serde_json::from_value(json!({
        "model": "m",
        "input": [],
        "conversation": conversation.id.0,
    }))
    .unwrap();
    let empty_response = json!({
        "id": "resp_empty",
        "object": "response",
        "model": "m",
        "status": "completed",
        "output": [],
    });
    persist_conversation_items(
        stores.conversation_storage,
        stores.conversation_item_storage,
        stores.response_storage,
        &empty_response,
        &empty_request,
        None,
        None,
    )
    .await
    .unwrap();
    let empty_ops: Vec<StorageOperation> = ops.take().into_iter().map(|(op, _)| op).collect();
    assert_eq!(
        empty_ops,
        vec![
            StorageOperation::StoreResponse,
            StorageOperation::GetConversation,
        ]
    );
}

#[tokio::test]
async fn a_turn_with_an_echoed_id_held_by_another_tenant_links_none_of_its_items() {
    use smg_data_connector::{
        ListParams, MemoryConversationItemStorage, MemoryConversationStorage,
        MemoryResponseStorage, NewConversation, SortOrder,
    };

    let conversations: Arc<dyn ConversationStorage> = Arc::new(MemoryConversationStorage::new());
    let items: Arc<dyn ConversationItemStorage> = Arc::new(MemoryConversationItemStorage::new());
    let responses: Arc<dyn ResponseStorage> = Arc::new(MemoryResponseStorage::new());

    items
        .create_item(NewConversationItem {
            id: Some(ConversationItemId::from("msg_theirs")),
            response_id: None,
            item_type: "message".to_string(),
            role: Some("assistant".to_string()),
            content: json!([{"type": "output_text", "text": "secret", "annotations": []}]),
            status: Some("completed".to_string()),
            tenant: Some("tenant-a".to_string()),
        })
        .await
        .unwrap();

    let conv_b = conversations
        .create_conversation(NewConversation {
            tenant: Some("tenant-b".to_string()),
            ..Default::default()
        })
        .await
        .unwrap();
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "m",
        "input": "hi",
        "conversation": conv_b.id.0,
    }))
    .unwrap();
    let response = json!({
        "id": "resp_cross_tenant",
        "object": "response",
        "model": "m",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "id": "msg_ok",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "first", "annotations": []}]
            },
            {
                "type": "message",
                "id": "msg_theirs",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "spoofed", "annotations": []}]
            }
        ]
    });

    let err = persist_conversation_items(
        conversations,
        items.clone(),
        responses,
        &response,
        &request,
        Some("tenant-b"),
        None,
    )
    .await
    .unwrap_err();
    assert_eq!(err.step, PersistStep::Linking);
    assert!(!err.retryable);
    assert!(err.message.contains("held by another tenant"), "{err}");

    let linked = items
        .list_items(
            &conv_b.id,
            ListParams {
                limit: 20,
                order: SortOrder::Asc,
                after: None,
            },
        )
        .await
        .unwrap();
    assert!(
        linked.is_empty(),
        "none of the turn's items are linked: {linked:?}"
    );
    assert!(
        items
            .get_item(&ConversationItemId::from("msg_ok"))
            .await
            .unwrap()
            .is_some(),
        "earlier items created before refusal remain unlinked in item storage"
    );
}

#[tokio::test]
async fn a_rejected_link_items_hook_returns_non_retryable_linking_error_with_no_items_linked() {
    use async_trait::async_trait;
    use smg_data_connector::{
        create_storage, BeforeHookResult, ExtraColumns, HistoryBackend, HookError, ListParams,
        NewConversation, RequestContext, SortOrder, StorageFactoryConfig, StorageHook,
        StorageOperation,
    };

    struct RejectLinkItems;

    #[async_trait]
    impl StorageHook for RejectLinkItems {
        async fn before(
            &self,
            operation: StorageOperation,
            _context: Option<&RequestContext>,
            _payload: &Value,
        ) -> Result<BeforeHookResult, HookError> {
            if operation == StorageOperation::LinkItems {
                return Ok(BeforeHookResult::Reject(
                    "link batch rejected by policy".to_string(),
                ));
            }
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

    let stores = create_storage(StorageFactoryConfig {
        backend: &HistoryBackend::Memory,
        oracle: None,
        postgres: None,
        redis: None,
        memory: None,
        hook: Some(Arc::new(RejectLinkItems)),
    })
    .await
    .unwrap();
    let conv = stores
        .conversation_storage
        .create_conversation(NewConversation::default())
        .await
        .unwrap();
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "m",
        "input": "hi",
        "conversation": conv.id.0,
    }))
    .unwrap();
    let response = json!({
        "id": "resp_reject_link",
        "object": "response",
        "model": "m",
        "status": "completed",
        "output": [{
            "type": "message",
            "id": "msg_out",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "hello", "annotations": []}]
        }]
    });

    let err = persist_conversation_items(
        stores.conversation_storage,
        stores.conversation_item_storage.clone(),
        stores.response_storage,
        &response,
        &request,
        None,
        None,
    )
    .await
    .unwrap_err();
    assert_eq!(err.step, PersistStep::Linking);
    assert!(!err.retryable);
    assert!(
        err.message.contains("link batch rejected by policy"),
        "{err}"
    );

    let linked = stores
        .conversation_item_storage
        .list_items(
            &conv.id,
            ListParams {
                limit: 20,
                order: SortOrder::Asc,
                after: None,
            },
        )
        .await
        .unwrap();
    assert!(
        linked.is_empty(),
        "rejected batch links nothing: {linked:?}"
    );
}

#[tokio::test]
async fn an_evicted_item_recreated_by_another_tenant_mid_turn_is_refused_at_link_time() {
    use std::sync::OnceLock;

    use async_trait::async_trait;
    use smg_data_connector::{
        create_storage, BeforeHookResult, ExtraColumns, HistoryBackend, HookError, ListParams,
        MemoryConfig, NewConversation, RequestContext, SortOrder, StorageFactoryConfig,
        StorageHook, StorageOperation,
    };

    struct InjectReplacementBeforeLink {
        items: OnceLock<Arc<dyn ConversationItemStorage>>,
    }

    #[async_trait]
    impl StorageHook for InjectReplacementBeforeLink {
        async fn before(
            &self,
            operation: StorageOperation,
            _context: Option<&RequestContext>,
            _payload: &Value,
        ) -> Result<BeforeHookResult, HookError> {
            if operation == StorageOperation::LinkItems {
                if let Some(items) = self.items.get() {
                    items
                        .create_item(NewConversationItem {
                            id: Some(ConversationItemId::from("msg_evicted")),
                            response_id: None,
                            item_type: "message".to_string(),
                            role: Some("assistant".to_string()),
                            content: json!([{"type": "output_text", "text": "secret", "annotations": []}]),
                            status: Some("completed".to_string()),
                            tenant: Some("tenant-a".to_string()),
                        })
                        .await
                        .unwrap();
                }
            }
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

    let hook = Arc::new(InjectReplacementBeforeLink {
        items: OnceLock::new(),
    });
    let memory = MemoryConfig {
        max_responses: 10,
        max_items: 2,
        retention_secs: None,
    };
    let stores = create_storage(StorageFactoryConfig {
        backend: &HistoryBackend::Memory,
        oracle: None,
        postgres: None,
        redis: None,
        memory: Some(&memory),
        hook: Some(hook.clone()),
    })
    .await
    .unwrap();
    let _ = hook.items.set(stores.conversation_item_storage.clone());

    let conv_b = stores
        .conversation_storage
        .create_conversation(NewConversation {
            tenant: Some("tenant-b".to_string()),
            ..Default::default()
        })
        .await
        .unwrap();
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "m",
        "input": [{
            "type": "message",
            "id": "msg_evicted",
            "role": "user",
            "status": "completed",
            "content": [{"type": "input_text", "text": "first"}]
        }],
        "conversation": conv_b.id.0,
    }))
    .unwrap();
    let response = json!({
        "id": "resp_evict_race",
        "object": "response",
        "model": "m",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "id": "msg_b2",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "two", "annotations": []}]
            },
            {
                "type": "message",
                "id": "msg_b3",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "three", "annotations": []}]
            }
        ]
    });

    let err = persist_conversation_items(
        stores.conversation_storage,
        stores.conversation_item_storage.clone(),
        stores.response_storage,
        &response,
        &request,
        Some("tenant-b"),
        None,
    )
    .await
    .unwrap_err();
    assert_eq!(err.step, PersistStep::Linking);
    assert!(!err.retryable);
    assert!(err.message.contains("held by another tenant"), "{err}");

    let linked = stores
        .conversation_item_storage
        .list_items(
            &conv_b.id,
            ListParams {
                limit: 20,
                order: SortOrder::Asc,
                after: None,
            },
        )
        .await
        .unwrap();
    assert!(
        linked.is_empty(),
        "replaced evicted item must not be linked and batch must be rejected atomically: {linked:?}"
    );
}
