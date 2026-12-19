use std::{collections::HashSet, time::Instant};

use super::*;

// ========================================================================
// ConversationId tests
// ========================================================================

#[test]
fn conversation_id_new_has_conv_prefix() {
    let id = ConversationId::new();
    assert!(
        id.0.starts_with("conv_"),
        "ConversationId should start with 'conv_', got: {id}"
    );
}

#[test]
fn conversation_id_new_generates_unique_ids() {
    let ids: HashSet<String> = (0..100).map(|_| ConversationId::new().0).collect();
    assert_eq!(ids.len(), 100, "all 100 ConversationIds should be unique");
}

#[test]
fn conversation_id_new_has_consistent_length() {
    // "conv_" (5 chars) + 50 hex chars = 55 total
    for _ in 0..10 {
        let id = ConversationId::new();
        assert_eq!(
            id.0.len(),
            55,
            "ConversationId should be 55 chars (conv_ + 50 hex), got {} chars: {id}",
            id.0.len()
        );
    }
}

#[test]
fn conversation_id_default_works_same_as_new() {
    let id = ConversationId::default();
    assert!(
        id.0.starts_with("conv_"),
        "Default ConversationId should start with 'conv_', got: {id}"
    );
    assert_eq!(id.0.len(), 55, "Default ConversationId should be 55 chars");
}

#[test]
fn conversation_id_from_string() {
    let id = ConversationId::from("my_custom_id".to_string());
    assert_eq!(id.0, "my_custom_id");
}

#[test]
fn conversation_id_from_str() {
    let id = ConversationId::from("my_custom_id");
    assert_eq!(id.0, "my_custom_id");
}

#[test]
fn conversation_id_display() {
    let id = ConversationId::from("conv_abc123");
    assert_eq!(format!("{id}"), "conv_abc123");
}

// ========================================================================
// ConversationItemId tests
// ========================================================================

#[test]
fn conversation_item_id_from_string() {
    let id = ConversationItemId::from("item_123".to_string());
    assert_eq!(id.0, "item_123");
}

#[test]
fn conversation_item_id_from_str() {
    let id = ConversationItemId::from("item_456");
    assert_eq!(id.0, "item_456");
}

#[test]
fn conversation_item_id_display() {
    let id = ConversationItemId::from("msg_abc");
    assert_eq!(format!("{id}"), "msg_abc");
}

// ========================================================================
// ResponseId tests
// ========================================================================

#[test]
fn response_id_new_generates_valid_ulid() {
    let id = ResponseId::new();
    // ULID strings are 26 characters, uppercase alphanumeric (Crockford Base32)
    assert_eq!(
        id.0.len(),
        26,
        "ULID string should be 26 chars, got {} chars: {}",
        id.0.len(),
        id.0
    );
    assert!(
        id.0.chars().all(|c| c.is_ascii_alphanumeric()),
        "ULID should contain only alphanumeric characters, got: {}",
        id.0
    );
}

#[test]
fn response_id_new_generates_unique_ids() {
    let ids: HashSet<String> = (0..100).map(|_| ResponseId::new().0).collect();
    assert_eq!(ids.len(), 100, "all 100 ResponseIds should be unique");
}

#[test]
fn response_id_default_works_same_as_new() {
    let id = ResponseId::default();
    assert_eq!(id.0.len(), 26, "Default ResponseId should be 26-char ULID");
}

#[test]
fn response_id_from_string() {
    let id = ResponseId::from("resp_custom".to_string());
    assert_eq!(id.0, "resp_custom");
}

#[test]
fn response_id_from_str() {
    let id = ResponseId::from("resp_custom");
    assert_eq!(id.0, "resp_custom");
}

// ========================================================================
// make_item_id() tests
// ========================================================================

#[test]
fn make_item_id_message_prefix() {
    let id = make_item_id("message");
    assert!(
        id.0.starts_with("msg_"),
        "message type should produce 'msg_' prefix, got: {id}"
    );
}

#[test]
fn make_item_id_reasoning_prefix() {
    let id = make_item_id("reasoning");
    assert!(
        id.0.starts_with("rs_"),
        "reasoning type should produce 'rs_' prefix, got: {id}"
    );
}

#[test]
fn make_item_id_mcp_call_prefix() {
    let id = make_item_id("mcp_call");
    assert!(
        id.0.starts_with("mcp_"),
        "mcp_call type should produce 'mcp_' prefix, got: {id}"
    );
}

#[test]
fn make_item_id_mcp_list_tools_prefix() {
    let id = make_item_id("mcp_list_tools");
    assert!(
        id.0.starts_with("mcpl_"),
        "mcp_list_tools type should produce 'mcpl_' prefix, got: {id}"
    );
}

#[test]
fn make_item_id_function_call_prefix() {
    let id = make_item_id("function_call");
    assert!(
        id.0.starts_with("fc_"),
        "function_call type should produce 'fc_' prefix, got: {id}"
    );
}

#[test]
fn make_item_id_unknown_type_uses_first_3_chars() {
    let id = make_item_id("custom_type");
    assert!(
        id.0.starts_with("cus_"),
        "unknown type 'custom_type' should produce 'cus_' prefix, got: {id}"
    );
}

#[test]
fn make_item_id_empty_type_uses_itm() {
    let id = make_item_id("");
    assert!(
        id.0.starts_with("itm_"),
        "empty type string should produce 'itm_' prefix, got: {id}"
    );
}

#[test]
fn make_item_id_correct_length() {
    // Each known prefix: prefix + "_" + 50 hex chars
    let test_cases = vec![
        ("message", "msg_"),
        ("reasoning", "rs_"),
        ("mcp_call", "mcp_"),
        ("mcp_list_tools", "mcpl_"),
        ("function_call", "fc_"),
    ];

    for (item_type, prefix) in test_cases {
        let id = make_item_id(item_type);
        let expected_len = prefix.len() + 50;
        assert_eq!(
            id.0.len(),
            expected_len,
            "make_item_id(\"{item_type}\") should be {expected_len} chars ('{prefix}' + 50 hex), got {} chars: {id}",
            id.0.len()
        );
    }

    // Unknown type: first 3 chars + "_" + 50 hex = 54 chars
    let id = make_item_id("custom_type");
    assert_eq!(
        id.0.len(),
        54,
        "unknown type should be 54 chars (3 char prefix + '_' + 50 hex), got {} chars: {id}",
        id.0.len()
    );

    // Empty type: "itm_" + 50 hex = 54 chars
    let id = make_item_id("");
    assert_eq!(
        id.0.len(),
        54,
        "empty type should be 54 chars ('itm_' + 50 hex), got {} chars: {id}",
        id.0.len()
    );
}

// ========================================================================
// Conversation tests
// ========================================================================

#[test]
fn conversation_new_generates_id_if_none_provided() {
    let conv = Conversation::new(NewConversation {
        id: None,
        metadata: None,
        tenant: None,
    });
    assert!(
        conv.id.0.starts_with("conv_"),
        "should generate a ConversationId when none provided, got: {}",
        conv.id
    );
}

#[test]
fn conversation_new_uses_provided_id() {
    let custom_id = ConversationId::from("my_conv_id");
    let conv = Conversation::new(NewConversation {
        id: Some(custom_id.clone()),
        metadata: None,
        tenant: None,
    });
    assert_eq!(conv.id, custom_id, "should use the provided ConversationId");
}

#[test]
fn conversation_with_parts_preserves_all_fields() {
    let id = ConversationId::from("test_id");
    let created_at = Utc::now();
    let mut metadata = ConversationMetadata::new();
    metadata.insert("key".to_string(), Value::String("value".to_string()));

    let conv = Conversation::with_parts(
        id.clone(),
        created_at,
        Some(metadata.clone()),
        Some("header:team-red".to_string()),
    );

    assert_eq!(conv.id, id);
    assert_eq!(conv.created_at, created_at);
    assert_eq!(conv.metadata, Some(metadata));
    assert_eq!(conv.tenant.as_deref(), Some("header:team-red"));
}

/// A chain is served down to the first record of another tenant; a head
/// of another tenant hides the whole chain.
#[test]
fn a_chain_is_cut_at_the_first_record_of_another_tenant() {
    let stored = |id: &str, tenant: Option<&str>| {
        let mut stored = StoredResponse::new(None);
        stored.id = ResponseId::from(id);
        stored.tenant = tenant.map(str::to_string);
        Arc::new(stored)
    };
    let ids = |chain: Vec<Arc<StoredResponse>>| {
        chain
            .iter()
            .map(|stored| stored.id.0.clone())
            .collect::<Vec<_>>()
    };
    let a = Some("header:a");
    let chain = || {
        vec![
            stored("resp_1", None),
            stored("resp_2", Some("header:b")),
            stored("resp_3", a),
            stored("resp_4", a),
        ]
    };
    assert_eq!(ids(visible_chain(chain(), a)), ["resp_3", "resp_4"]);
    assert!(
        visible_chain(chain(), Some("header:b")).is_empty(),
        "the head is a's"
    );
    assert!(visible_chain(chain(), None).is_empty());
    let shared = vec![stored("resp_1", None), stored("resp_2", None)];
    assert_eq!(
        ids(visible_chain(shared, Some("header:b"))),
        ["resp_1", "resp_2"],
        "records without a tenant are served as before"
    );
    assert!(visible_chain(Vec::new(), a).is_empty());
}

/// The cut is made in the list the caller hands over: a chain with nothing
/// hidden comes back in its own buffer, and behind a hidden record the
/// visible ones move to the front of that buffer. No second list is built.
#[test]
fn a_chain_is_cut_in_the_list_it_came_in() {
    let stored = |id: &str, tenant: Option<&str>| {
        let mut stored = StoredResponse::new(None);
        stored.id = ResponseId::from(id);
        stored.tenant = tenant.map(str::to_string);
        Arc::new(stored)
    };
    let a = Some("header:a");

    let whole = vec![
        stored("resp_1", a),
        stored("resp_2", None),
        stored("resp_3", a),
    ];
    let buffer = whole.as_ptr();
    let seen = visible_chain(whole, a);
    assert_eq!(seen.len(), 3);
    assert_eq!(seen.as_ptr(), buffer, "a whole chain is answered as it is");

    let cut = vec![
        stored("resp_1", Some("header:b")),
        stored("resp_2", a),
        stored("resp_3", a),
    ];
    let buffer = cut.as_ptr();
    let seen = visible_chain(cut, a);
    let ids: Vec<&str> = seen.iter().map(|stored| stored.id.0.as_str()).collect();
    assert_eq!(ids, ["resp_2", "resp_3"]);
    assert_eq!(seen.as_ptr(), buffer, "a cut chain keeps its list");
}

/// A record stored under a tenant is served to that tenant only; a record
/// stored under none is served to every caller, as before.
#[test]
fn tenant_scope_serves_a_tenanted_record_to_its_tenant_only() {
    assert!(tenant_scope_allows(None, None));
    assert!(tenant_scope_allows(None, Some("header:b")));
    assert!(tenant_scope_allows(Some("header:a"), Some("header:a")));
    assert!(!tenant_scope_allows(Some("header:a"), Some("header:b")));
    assert!(!tenant_scope_allows(Some("header:a"), None));

    let mut response = StoredResponse::new(None);
    assert!(response.is_visible_to(Some("auth:anyone")));
    response.tenant = Some("auth:team-red".to_string());
    assert!(response.is_visible_to(Some("auth:team-red")));
    assert!(!response.is_visible_to(Some("auth:team-blue")));
    assert!(!response.is_visible_to(None));

    let conversation = Conversation::new(NewConversation {
        id: None,
        metadata: None,
        tenant: Some("header:team-red".to_string()),
    });
    assert_eq!(conversation.tenant.as_deref(), Some("header:team-red"));
    assert!(conversation.is_visible_to(Some("header:team-red")));
    assert!(!conversation.is_visible_to(Some("header:team-blue")));
    assert!(!conversation.is_visible_to(None));
}

// ========================================================================
// StoredResponse tests
// ========================================================================

#[test]
fn stored_response_new_none_has_no_previous() {
    let resp = StoredResponse::new(None);
    assert!(
        resp.previous_response_id.is_none(),
        "new(None) should have no previous_response_id"
    );
}

#[test]
fn stored_response_new_some_has_correct_previous() {
    let prev_id = ResponseId::from("prev_123");
    let resp = StoredResponse::new(Some(prev_id.clone()));
    assert_eq!(
        resp.previous_response_id,
        Some(prev_id),
        "new(Some(id)) should set previous_response_id"
    );
}

#[test]
fn stored_response_default_works() {
    let resp = StoredResponse::default();
    assert!(
        resp.previous_response_id.is_none(),
        "default() should have no previous_response_id"
    );
    assert_eq!(
        resp.input,
        Value::Array(vec![]),
        "default input should be empty array"
    );
    assert_eq!(
        resp.raw_response,
        Value::Null,
        "default raw_response should be Null"
    );
}

// ========================================================================
// ResponseChain tests
// ========================================================================

#[test]
fn response_chain_new_creates_empty_chain() {
    let chain = ResponseChain::new();
    assert!(
        chain.responses.is_empty(),
        "new chain should have no responses"
    );
    assert!(
        chain.metadata.is_empty(),
        "new chain should have no metadata"
    );
}

#[test]
fn response_chain_add_response_appends() {
    let mut chain = ResponseChain::new();
    let r1 = StoredResponse::new(None);
    let r2 = StoredResponse::new(None);
    let r1_id = r1.id.clone();
    let r2_id = r2.id.clone();

    chain.add_response(r1);
    assert_eq!(chain.responses.len(), 1, "chain should have 1 response");

    chain.add_response(r2);
    assert_eq!(chain.responses.len(), 2, "chain should have 2 responses");
    assert_eq!(chain.responses[0].id, r1_id, "first response should be r1");
    assert_eq!(chain.responses[1].id, r2_id, "second response should be r2");
}

// ========================================================================
// AddedAtSequence tests
// ========================================================================

#[test]
fn added_at_sequence_stamps_strictly_increase_at_microsecond_resolution() {
    let mut stamps = AddedAtSequence::new();
    let started = Utc::now();
    let mut previous = stamps.next_added_at();
    assert!(previous >= started.trunc_subsecs(6));
    // A tight loop asks faster than the clock moves: every stamp still gets its own
    // microsecond...
    for _ in 0..1000 {
        let next = stamps.next_added_at();
        assert!(next.timestamp_micros() > previous.timestamp_micros());
        assert_eq!(
            next.timestamp_subsec_nanos() % 1000,
            0,
            "whole microseconds"
        );
        previous = next;
    }
    // ...and the sequence runs at most one microsecond per stamp ahead of the clock.
    assert!(previous <= Utc::now() + chrono::TimeDelta::microseconds(1001));
}

#[test]
fn added_at_sequence_follows_the_clock_once_it_has_moved() {
    let mut stamps = AddedAtSequence::new();
    let first = stamps.next_added_at();
    std::thread::sleep(Duration::from_millis(2));
    let second = stamps.next_added_at();
    assert!(second - first >= chrono::TimeDelta::milliseconds(1));
}

/// A store that overrides neither conditional write runs the trait's
/// read-then-write defaults: a record that cannot be read is an error to
/// the caller, never an open record, and nothing is written; a closed
/// record is handed back and left as it is; a missing one takes nothing;
/// an open one takes the write.
#[tokio::test]
async fn the_default_conditional_writes_write_nothing_over_a_record_they_cannot_read() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use parking_lot::Mutex;

    enum Read {
        Fails,
        Answers(Option<Box<StoredResponse>>),
    }

    struct PlainStore {
        read: Mutex<Read>,
        stores: AtomicUsize,
    }

    #[async_trait]
    impl ResponseStorage for PlainStore {
        async fn store_response(&self, response: StoredResponse) -> ResponseResult<ResponseId> {
            self.stores.fetch_add(1, Ordering::SeqCst);
            Ok(response.id)
        }

        async fn get_response(
            &self,
            _response_id: &ResponseId,
        ) -> ResponseResult<Option<StoredResponse>> {
            match &*self.read.lock() {
                Read::Fails => Err(ResponseStorageError::Timeout("read timed out".to_string())),
                Read::Answers(record) => Ok(record.as_deref().cloned()),
            }
        }

        async fn delete_response(&self, _response_id: &ResponseId) -> ResponseResult<()> {
            Ok(())
        }

        async fn list_identifier_responses(
            &self,
            _identifier: &str,
            _tenant: Option<&str>,
            _limit: Option<usize>,
        ) -> ResponseResult<Vec<StoredResponse>> {
            Ok(Vec::new())
        }

        async fn delete_identifier_responses(
            &self,
            _identifier: &str,
            _tenant: Option<&str>,
        ) -> ResponseResult<usize> {
            Ok(0)
        }
    }

    let record = |status: &str| {
        let mut response = StoredResponse::new(None);
        response.id = ResponseId::from("resp_1");
        response.raw_response = serde_json::json!({"id": "resp_1", "status": status});
        response
    };
    let moved = serde_json::json!({"id": "resp_1", "status": "in_progress"});
    let store = PlainStore {
        read: Mutex::new(Read::Fails),
        stores: AtomicUsize::new(0),
    };
    let stores = || store.stores.load(Ordering::SeqCst);

    assert!(
        store
            .store_response_if_open(record("completed"))
            .await
            .is_err(),
        "a failed read is the caller's error, not an open record"
    );
    assert!(store
        .update_response_object_if_open(&ResponseId::from("resp_1"), moved.clone())
        .await
        .is_err());
    assert_eq!(
        stores(),
        0,
        "nothing is written while the record's state is unknown"
    );

    *store.read.lock() = Read::Answers(Some(Box::new(record("cancelled"))));
    let ConditionalStore::Closed(current) = store
        .store_response_if_open(record("completed"))
        .await
        .unwrap()
    else {
        panic!("a cancelled record is closed");
    };
    assert_eq!(current.raw_response["status"], "cancelled");
    assert!(matches!(
        store
            .update_response_object_if_open(&ResponseId::from("resp_1"), moved.clone())
            .await
            .unwrap(),
        ConditionalStore::Closed(_)
    ));
    assert_eq!(stores(), 0, "a closed record is left as it is");

    *store.read.lock() = Read::Answers(None);
    assert!(matches!(
        store
            .store_response_if_open(record("completed"))
            .await
            .unwrap(),
        ConditionalStore::Missing
    ));
    assert!(matches!(
        store
            .update_response_object_if_open(&ResponseId::from("resp_1"), moved.clone())
            .await
            .unwrap(),
        ConditionalStore::Missing
    ));
    assert_eq!(stores(), 0, "nothing is written under a missing id");

    *store.read.lock() = Read::Answers(Some(Box::new(record("queued"))));
    assert!(matches!(
        store
            .store_response_if_open(record("completed"))
            .await
            .unwrap(),
        ConditionalStore::Stored
    ));
    assert!(matches!(
        store
            .update_response_object_if_open(&ResponseId::from("resp_1"), moved)
            .await
            .unwrap(),
        ConditionalStore::Stored
    ));
    assert_eq!(stores(), 2, "an open record takes both writes");
}

/// The default page read asks the list read for one row beyond the page and says the
/// list ended where none came: a last page that is exactly full ends the list, and a
/// count of 0 says whether the list holds a row at all.
#[tokio::test]
async fn the_default_page_read_says_the_list_ended_where_no_row_came_beyond_the_page() {
    let store = crate::memory::MemoryConversationItemStorage::new();
    let (conversation_id, ids) = crate::test_support::a_conversation_of(&store, 3).await;
    let empty = ConversationId::from("conv_empty");
    // The conversation, the row of the cursor, the count, then the rows listed and
    // whether the list ended.
    for (conversation, after, limit, rows, ended) in [
        (&conversation_id, None, 3, &ids[..], true),
        (&conversation_id, None, 2, &ids[..2], false),
        (&conversation_id, Some(0), 2, &ids[1..], true),
        (&conversation_id, Some(0), 1, &ids[1..2], false),
        (&conversation_id, Some(2), 2, &ids[3..], true),
        (&conversation_id, None, 0, &ids[..0], false),
        (&empty, None, 0, &ids[..0], true),
        (&empty, None, 2, &ids[..0], true),
    ] {
        let params = ListParams {
            limit,
            order: SortOrder::Asc,
            after: after.map(|row: usize| ids[row].0.clone()),
        };
        let (page, said) = store.list_page(conversation, params).await.unwrap();
        let listed: Vec<&ConversationItemId> = page.iter().map(|item| &item.id).collect();
        assert_eq!(
            (listed, said),
            (rows.iter().collect(), ended),
            "a page of {limit} behind row {after:?}"
        );
    }
}

/// A store of the five required methods takes the trait's scoped walk, as a remote
/// store does: over a chain longer than the depth limit it keeps what the in-memory
/// walk keeps, the newest records, and reads no record beyond those it keeps.
#[tokio::test]
async fn the_default_scoped_walk_keeps_what_the_in_memory_walk_keeps() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct PlainStore {
        inner: crate::memory::MemoryResponseStorage,
        reads: AtomicUsize,
    }

    #[async_trait]
    impl ResponseStorage for PlainStore {
        async fn store_response(&self, response: StoredResponse) -> ResponseResult<ResponseId> {
            self.inner.store_response(response).await
        }

        async fn get_response(
            &self,
            response_id: &ResponseId,
        ) -> ResponseResult<Option<StoredResponse>> {
            self.reads.fetch_add(1, Ordering::SeqCst);
            self.inner.get_response(response_id).await
        }

        async fn delete_response(&self, response_id: &ResponseId) -> ResponseResult<()> {
            self.inner.delete_response(response_id).await
        }

        async fn list_identifier_responses(
            &self,
            identifier: &str,
            tenant: Option<&str>,
            limit: Option<usize>,
        ) -> ResponseResult<Vec<StoredResponse>> {
            self.inner
                .list_identifier_responses(identifier, tenant, limit)
                .await
        }

        async fn delete_identifier_responses(
            &self,
            identifier: &str,
            tenant: Option<&str>,
        ) -> ResponseResult<usize> {
            self.inner
                .delete_identifier_responses(identifier, tenant)
                .await
        }
    }

    let store = PlainStore {
        inner: crate::memory::MemoryResponseStorage::new(),
        reads: AtomicUsize::new(0),
    };
    let mut newest = None;
    for _ in 0..150 {
        let response = StoredResponse::new(newest.take());
        newest = Some(store.store_response(response).await.unwrap());
    }
    let newest = newest.unwrap();
    let ids = |chain: &ResponseChain| -> Vec<ResponseId> {
        chain
            .responses
            .iter()
            .map(|response| response.id.clone())
            .collect()
    };

    let walked = store.get_response_chain_for(&newest, None).await.unwrap();
    let kept = store
        .inner
        .get_response_chain_for(&newest, None)
        .await
        .unwrap();
    assert_eq!(ids(&walked), ids(&kept), "the newest records, oldest first");
    assert_eq!(
        store.reads.load(Ordering::SeqCst),
        walked.responses.len(),
        "no record is read beyond those kept"
    );
}

/// A start-up connect that never returns (a store that accepts and never
/// answers behind a driver that connects synchronously) is a verdict at
/// the bound; a connect that fails is a verdict at once; no bound is no
/// bound. The bound ends the wait, not the connect's thread, which runs
/// on, outside the runtime.
#[tokio::test]
async fn a_blocking_start_up_connect_that_never_returns_is_refused_at_the_bound() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let returned = Arc::new(AtomicBool::new(false));
    let flag = returned.clone();
    let started = Instant::now();
    let verdict = contact_blocking(Some(Duration::from_secs(1)), move || {
        std::thread::sleep(Duration::from_secs(3));
        flag.store(true, Ordering::SeqCst);
        Ok::<(), String>(())
    })
    .await;
    let elapsed = started.elapsed();
    assert!(
        matches!(verdict, Err(StoreContactError::NoAnswer)),
        "{verdict:?}"
    );
    assert!(
        elapsed >= Duration::from_secs(1) && elapsed < Duration::from_secs(3),
        "verdict after {elapsed:?}; the bound is 1 s"
    );
    assert!(
        !returned.load(Ordering::SeqCst),
        "the connect's thread is still running when the verdict is given"
    );

    let failed = contact_blocking(Some(Duration::from_secs(1)), || {
        Err::<(), String>("refused".into())
    })
    .await;
    assert!(
        matches!(failed, Err(StoreContactError::Failed(ref cause)) if cause == "refused"),
        "{failed:?}"
    );
    let unbounded = contact_blocking(None, || Ok::<u8, String>(7)).await;
    assert!(matches!(unbounded, Ok(7)), "{unbounded:?}");
}

/// The connect the bound gave up on runs on a thread of its own, not in
/// the runtime's blocking pool: a runtime that shuts down after the
/// verdict does not wait for it, so the start-up error reaches the
/// operator and the process exits. A connect in the blocking pool holds
/// the runtime's drop for as long as the driver blocks, which is what this
/// test refuses: the runtime of its own, the verdict at the bound, then
/// the drop, all within a few seconds while the connect sleeps on.
#[test]
fn a_start_up_connect_the_bound_gave_up_on_does_not_hold_the_runtime_s_shutdown() {
    use std::sync::mpsc;

    let (done_tx, done_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("a runtime of the test's own");
        let verdict = runtime.block_on(contact_blocking(Some(Duration::from_secs(1)), || {
            std::thread::sleep(Duration::from_secs(30));
            Ok::<(), String>(())
        }));
        assert!(
            matches!(verdict, Err(StoreContactError::NoAnswer)),
            "{verdict:?}"
        );
        drop(runtime);
        let _ = done_tx.send(());
    });
    done_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("the runtime shut down while the connect's thread still ran");
}
