use chrono::{TimeZone, Utc};
use serde_json::json;

use super::*;

// ========================================================================
// ConversationItem Tests
// ========================================================================

fn make_item(
    item_type: &str,
    role: Option<&str>,
    content: serde_json::Value,
) -> NewConversationItem {
    NewConversationItem {
        id: None,
        response_id: None,
        item_type: item_type.to_string(),
        role: role.map(|r| r.to_string()),
        content,
        status: Some("completed".to_string()),
        tenant: None,
    }
}

#[tokio::test]
async fn links_a_microsecond_apart_within_one_second_list_in_added_at_order() {
    let store = MemoryConversationItemStorage::new();
    let conv: ConversationId = "conv_same_second".into();

    // Ids in the reverse of the link order: a store that keys its links by whole seconds
    // ties the three and lists them by id, backwards.
    let mut ids = Vec::new();
    for id in ["msg_z", "msg_m", "msg_a"] {
        let mut item = make_item("message", Some("user"), json!([]));
        item.id = Some(ConversationItemId::from(id));
        ids.push(store.create_item(item).await.unwrap().id);
    }
    let base = Utc.timestamp_opt(1_700_000_000, 0).single().unwrap();
    for (i, id) in ids.iter().enumerate() {
        let added_at = base + TimeDelta::microseconds(i as i64);
        store.link_item(&conv, id, added_at).await.unwrap();
    }

    let list = |order: SortOrder, after: Option<&str>| {
        let store = store.clone();
        let conv = conv.clone();
        let params = ListParams {
            limit: 10,
            order,
            after: after.map(String::from),
        };
        async move {
            store
                .list_items(&conv, params)
                .await
                .unwrap()
                .into_iter()
                .map(|item| item.id.0)
                .collect::<Vec<_>>()
        }
    };

    assert_eq!(
        list(SortOrder::Asc, None).await,
        ["msg_z", "msg_m", "msg_a"]
    );
    assert_eq!(
        list(SortOrder::Desc, None).await,
        ["msg_a", "msg_m", "msg_z"]
    );
    assert_eq!(
        list(SortOrder::Asc, Some("msg_z")).await,
        ["msg_m", "msg_a"]
    );
    assert_eq!(
        list(SortOrder::Desc, Some("msg_a")).await,
        ["msg_m", "msg_z"]
    );
}

#[tokio::test]
async fn test_list_ordering_and_cursors() {
    let store = MemoryConversationItemStorage::new();
    let conv: ConversationId = "conv_test".into();

    // Create 3 items and link them at controlled timestamps
    let i1 = store
        .create_item(make_item("message", Some("user"), json!([])))
        .await
        .unwrap();
    let i2 = store
        .create_item(make_item("message", Some("assistant"), json!([])))
        .await
        .unwrap();
    let i3 = store
        .create_item(make_item("reasoning", None, json!([])))
        .await
        .unwrap();

    let t1 = Utc.timestamp_opt(1_700_000_001, 0).single().unwrap();
    let t2 = Utc.timestamp_opt(1_700_000_002, 0).single().unwrap();
    let t3 = Utc.timestamp_opt(1_700_000_003, 0).single().unwrap();

    store.link_item(&conv, &i1.id, t1).await.unwrap();
    store.link_item(&conv, &i2.id, t2).await.unwrap();
    store.link_item(&conv, &i3.id, t3).await.unwrap();

    // Desc order, no cursor
    let desc = store
        .list_items(
            &conv,
            ListParams {
                limit: 2,
                order: SortOrder::Desc,
                after: None,
            },
        )
        .await
        .unwrap();
    assert!(desc.len() >= 2);
    assert_eq!(desc[0].id, i3.id);
    assert_eq!(desc[1].id, i2.id);

    // Desc with cursor = i2 -> expect i1 next
    let desc_after = store
        .list_items(
            &conv,
            ListParams {
                limit: 2,
                order: SortOrder::Desc,
                after: Some(i2.id.0.clone()),
            },
        )
        .await
        .unwrap();
    assert!(!desc_after.is_empty());
    assert_eq!(desc_after[0].id, i1.id);

    // Asc order, no cursor
    let asc = store
        .list_items(
            &conv,
            ListParams {
                limit: 2,
                order: SortOrder::Asc,
                after: None,
            },
        )
        .await
        .unwrap();
    assert!(asc.len() >= 2);
    assert_eq!(asc[0].id, i1.id);
    assert_eq!(asc[1].id, i2.id);

    // Asc with cursor = i2 -> expect i3 next
    let asc_after = store
        .list_items(
            &conv,
            ListParams {
                limit: 2,
                order: SortOrder::Asc,
                after: Some(i2.id.0.clone()),
            },
        )
        .await
        .unwrap();
    assert!(!asc_after.is_empty());
    assert_eq!(asc_after[0].id, i3.id);
}

/// A conversation longer than a listing's limit: under `Desc` the listing
/// is the newest items, newest first (the window a request replays, put
/// back in stored order by its loader); under `Asc` the oldest, oldest
/// first (the public listing's default page). The same limit, the two
/// ends of the conversation.
#[tokio::test]
async fn a_conversation_longer_than_the_listing_lists_its_newest_items_under_desc_and_its_oldest_under_asc(
) {
    let store = MemoryConversationItemStorage::new();
    let conv: ConversationId = "conv_long".into();
    let mut stamps = AddedAtSequence::new();
    let mut ids = Vec::new();
    for _ in 0..150 {
        let item = store
            .create_item(make_item("message", Some("user"), json!([])))
            .await
            .unwrap();
        store
            .link_item(&conv, &item.id, stamps.next_added_at())
            .await
            .unwrap();
        ids.push(item.id);
    }
    let list = |order: SortOrder| {
        let store = store.clone();
        let conv = conv.clone();
        async move {
            store
                .list_items(
                    &conv,
                    ListParams {
                        limit: 101,
                        order,
                        after: None,
                    },
                )
                .await
                .unwrap()
                .into_iter()
                .map(|item| item.id)
                .collect::<Vec<_>>()
        }
    };

    let newest_first: Vec<ConversationItemId> = ids[49..].iter().rev().cloned().collect();
    assert_eq!(list(SortOrder::Desc).await, newest_first);
    assert_eq!(list(SortOrder::Asc).await, ids[..101].to_vec());
}

/// A listing asked for no item lists none: in either order, from the head, behind
/// a cursor the conversation holds and behind one it does not. Asked for one item
/// over the same conversation it lists one.
#[tokio::test]
async fn a_listing_asked_for_no_item_lists_none() {
    let store = MemoryConversationItemStorage::new();
    let conv: ConversationId = "conv_zero".into();
    let mut stamps = AddedAtSequence::new();
    let mut ids = Vec::new();
    for _ in 0..3 {
        let item = store
            .create_item(make_item("message", Some("user"), json!([])))
            .await
            .unwrap();
        store
            .link_item(&conv, &item.id, stamps.next_added_at())
            .await
            .unwrap();
        ids.push(item.id);
    }
    let cursors = [
        None,
        Some(ids[1].0.clone()),
        Some("msg_unknown".to_string()),
    ];
    for order in [SortOrder::Asc, SortOrder::Desc] {
        for after in &cursors {
            for (limit, rows) in [(0, 0), (1, 1)] {
                let listed = store
                    .list_items(
                        &conv,
                        ListParams {
                            limit,
                            order,
                            after: after.clone(),
                        },
                    )
                    .await
                    .unwrap();
                assert_eq!(
                    listed.len(),
                    rows,
                    "limit {limit} {order:?} after {after:?}"
                );
            }
        }
    }
}

// ========================================================================
// Response Tests
// ========================================================================

#[tokio::test]
async fn unstored_terminal_records_past_the_cutoff_are_deleted_and_the_rest_kept() {
    let store = MemoryResponseStorage::new();
    let cutoff = Utc::now();
    let past = cutoff.timestamp() - 60;
    let later = cutoff.timestamp() + 60;
    for (id, raw) in [
        (
            "resp_old_unstored",
            json!({"status": "completed", "store": false, "completed_at": past}),
        ),
        (
            "resp_fresh_unstored",
            json!({"status": "failed", "store": false, "completed_at": later}),
        ),
        (
            "resp_old_stored",
            json!({"status": "completed", "store": true, "completed_at": past}),
        ),
        (
            "resp_running_unstored",
            json!({"status": "in_progress", "store": false}),
        ),
    ] {
        let mut response = StoredResponse::new(None);
        response.id = ResponseId::from(id);
        response.safety_identifier = Some("user-1".to_string());
        response.raw_response = raw;
        store.store_response(response).await.unwrap();
    }

    assert_eq!(store.delete_unstored_older_than(cutoff).await.unwrap(), 1);

    assert!(store
        .get_response(&ResponseId::from("resp_old_unstored"))
        .await
        .unwrap()
        .is_none());
    for kept in [
        "resp_fresh_unstored",
        "resp_old_stored",
        "resp_running_unstored",
    ] {
        assert!(
            store
                .get_response(&ResponseId::from(kept))
                .await
                .unwrap()
                .is_some(),
            "{kept}"
        );
    }
    // The identifier index lost the one entry with the record.
    let listed = store
        .list_identifier_responses("user-1", None, None)
        .await
        .unwrap();
    assert_eq!(listed.len(), 3);
    // A second pass finds nothing left to do.
    assert_eq!(store.delete_unstored_older_than(cutoff).await.unwrap(), 0);
}

#[tokio::test]
async fn test_store_with_custom_id() {
    let store = MemoryResponseStorage::new();
    let mut response = StoredResponse::new(None);
    response.id = ResponseId::from("resp_custom");
    response.input = json!("Input");
    response.raw_response = json!({"output": "Output"});
    store.store_response(response.clone()).await.unwrap();
    let retrieved = store
        .get_response(&ResponseId::from("resp_custom"))
        .await
        .unwrap();
    assert!(retrieved.is_some());
    assert_eq!(retrieved.unwrap().raw_response["output"], json!("Output"));
}

/// A record the count bound dropped, whose id another record took
/// since, is not written over and not removed by the writer that held
/// it: the held writes answer false and the newer record stays.
#[tokio::test]
async fn a_held_write_leaves_a_place_taken_again() {
    let store = MemoryResponseStorage::with_config(&MemoryConfig {
        max_responses: 1,
        ..MemoryConfig::default()
    });
    let mut first = StoredResponse::new(None);
    first.id = ResponseId::from("resp_held");
    first.raw_response = json!({"output": "first"});
    let held = store.store_response_if_absent(first).expect("an absent id");
    let mut other = StoredResponse::new(None);
    other.id = ResponseId::from("resp_other");
    assert!(store.store_response_if_absent(other).is_ok());
    let mut taker = StoredResponse::new(None);
    taker.id = ResponseId::from("resp_held");
    taker.raw_response = json!({"output": "taker"});
    let taker = store
        .store_response_if_absent(taker)
        .expect("the bound dropped the held record, its id is free");
    let mut late = StoredResponse::new(None);
    late.id = ResponseId::from("resp_held");
    late.raw_response = json!({"output": "late"});
    assert!(!store.replace_response_if_held(&held, late));
    assert!(!store.remove_response_if_held(&held));
    let kept = store
        .get_response(&ResponseId::from("resp_held"))
        .await
        .unwrap()
        .expect("the taker's record");
    assert_eq!(kept.raw_response["output"], json!("taker"));
    let mut final_ = StoredResponse::new(None);
    final_.id = ResponseId::from("resp_held");
    final_.raw_response = json!({"output": "final"});
    assert!(store.replace_response_if_held(&taker, final_));
    let written = store
        .get_response(&ResponseId::from("resp_held"))
        .await
        .unwrap()
        .expect("the final record");
    assert_eq!(written.raw_response["output"], json!("final"));
    assert!(
        !store.remove_response_if_held(&taker),
        "the final record is a new record under the id, not the taker's"
    );
}

/// A write under a taken id is refused, the record handed back, and the
/// first record stays.
#[tokio::test]
async fn a_write_under_a_taken_id_leaves_the_first_record() {
    let store = MemoryResponseStorage::new();
    let mut first = StoredResponse::new(None);
    first.id = ResponseId::from("resp_taken");
    first.raw_response = json!({"output": "first"});
    assert!(store.store_response_if_absent(first).is_ok());
    let mut second = StoredResponse::new(None);
    second.id = ResponseId::from("resp_taken");
    second.raw_response = json!({"output": "second"});
    let refused = store
        .store_response_if_absent(second)
        .expect_err("the id is taken");
    assert_eq!(refused.raw_response["output"], json!("second"));
    let kept = store
        .get_response(&ResponseId::from("resp_taken"))
        .await
        .unwrap()
        .expect("the first record");
    assert_eq!(kept.raw_response["output"], json!("first"));
    assert_eq!(store.stats().response_count, 1);
}

/// A write through the conditional store drops what is over the count
/// bound, like any write.
#[tokio::test]
async fn a_store_if_absent_write_keeps_the_count_bound() {
    let store = MemoryResponseStorage::with_config(&MemoryConfig {
        max_responses: 2,
        ..MemoryConfig::default()
    });
    for i in 1..=3 {
        let mut response = StoredResponse::new(None);
        response.id = ResponseId::from(format!("resp_{i}"));
        assert!(store.store_response_if_absent(response).is_ok());
    }
    assert_eq!(store.stats().response_count, 2);
    assert!(
        store
            .get_response(&ResponseId::from("resp_1"))
            .await
            .unwrap()
            .is_none(),
        "the first record went"
    );
}

/// A record past the retention does not block a write under its id:
/// the eviction runs before the presence check.
#[tokio::test]
async fn an_expired_record_does_not_block_a_write_under_its_id() {
    let store = MemoryResponseStorage::with_config(&MemoryConfig {
        retention_secs: Some(60),
        ..MemoryConfig::default()
    });
    let written = Utc::now();
    let mut aged = StoredResponse::new(None);
    aged.id = ResponseId::from("resp_aged");
    aged.raw_response = json!({"output": "old"});
    assert!(store.store_response_if_absent_at(aged, written).is_ok());
    let mut fresh = StoredResponse::new(None);
    fresh.id = ResponseId::from("resp_aged");
    fresh.raw_response = json!({"output": "new"});
    assert!(store
        .store_response_if_absent_at(fresh, written + TimeDelta::seconds(61))
        .is_ok());
    let kept = store
        .get_response(&ResponseId::from("resp_aged"))
        .await
        .unwrap()
        .expect("the new record");
    assert_eq!(kept.raw_response["output"], json!("new"));
    assert_eq!(store.stats().response_count, 1);
}

#[tokio::test]
async fn storing_under_an_existing_id_replaces_the_record_and_keeps_one_index_entry() {
    let store = MemoryResponseStorage::new();
    let mut queued = StoredResponse::new(None);
    queued.id = ResponseId::from("resp_bg");
    queued.safety_identifier = Some("user-1".to_string());
    queued.raw_response = json!({"id": "resp_bg", "status": "queued", "output": []});
    store.store_response(queued.clone()).await.unwrap();

    let mut done = queued;
    done.raw_response =
        json!({"id": "resp_bg", "status": "completed", "output": [{"id": "msg_1"}]});
    store.store_response(done).await.unwrap();

    let stored = store
        .get_response(&ResponseId::from("resp_bg"))
        .await
        .unwrap()
        .expect("the record stays under its id");
    assert_eq!(stored.raw_response["status"], "completed");
    let listed = store
        .list_identifier_responses("user-1", None, None)
        .await
        .unwrap();
    assert_eq!(listed.len(), 1, "one record, one index entry");
    assert_eq!(store.stats().response_count, 1);
}

#[tokio::test]
async fn a_conditional_store_replaces_an_open_record_and_refuses_a_closed_or_missing_one() {
    let store = MemoryResponseStorage::new();
    let record = |status: &str| {
        let mut response = StoredResponse::new(None);
        response.id = ResponseId::from("resp_1");
        response.safety_identifier = Some("user-1".to_string());
        response.raw_response = json!({"id": "resp_1", "background": true, "status": status});
        response
    };
    assert!(matches!(
        store
            .store_response_if_open(record("in_progress"))
            .await
            .unwrap(),
        ConditionalStore::Missing
    ));
    assert!(store
        .get_response(&ResponseId::from("resp_1"))
        .await
        .unwrap()
        .is_none());

    store.store_response(record("queued")).await.unwrap();
    assert!(matches!(
        store
            .store_response_if_open(record("in_progress"))
            .await
            .unwrap(),
        ConditionalStore::Stored
    ));
    let stored = store
        .get_response(&ResponseId::from("resp_1"))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(stored.raw_response["status"], "in_progress");
    assert!(matches!(
        store
            .store_response_if_open(record("cancelled"))
            .await
            .unwrap(),
        ConditionalStore::Stored
    ));

    // Closed: the write is refused and the record handed back as it is.
    let ConditionalStore::Closed(current) = store
        .store_response_if_open(record("completed"))
        .await
        .unwrap()
    else {
        panic!("a cancelled record is closed");
    };
    assert_eq!(current.raw_response["status"], "cancelled");
    let stored = store
        .get_response(&ResponseId::from("resp_1"))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(stored.raw_response["status"], "cancelled");
    assert_eq!(store.stats().response_count, 1);
    assert_eq!(
        store
            .list_identifier_responses("user-1", None, None)
            .await
            .unwrap()
            .len(),
        1,
        "one record, one index entry"
    );
}

#[tokio::test]
async fn a_transition_moves_the_stored_object_and_keeps_the_rest_of_the_record() {
    let store = MemoryResponseStorage::new();
    let mut response = StoredResponse::new(None);
    response.id = ResponseId::from("resp_1");
    response.safety_identifier = Some("user-1".to_string());
    response.model = Some("m".to_string());
    response.raw_response = json!({"id": "resp_1", "background": true, "status": "queued"});
    assert!(matches!(
        store
            .update_response_object_if_open(
                &ResponseId::from("resp_1"),
                json!({"id": "resp_1", "status": "in_progress"})
            )
            .await
            .unwrap(),
        ConditionalStore::Missing
    ));
    store.store_response(response).await.unwrap();
    assert!(matches!(
        store
            .update_response_object_if_open(
                &ResponseId::from("resp_1"),
                json!({"id": "resp_1", "background": true, "status": "cancelled"})
            )
            .await
            .unwrap(),
        ConditionalStore::Stored
    ));
    let stored = store
        .get_response(&ResponseId::from("resp_1"))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(stored.raw_response["status"], "cancelled");
    assert_eq!(stored.safety_identifier.as_deref(), Some("user-1"));
    assert_eq!(stored.model.as_deref(), Some("m"));
    let ConditionalStore::Closed(current) = store
        .update_response_object_if_open(
            &ResponseId::from("resp_1"),
            json!({"id": "resp_1", "status": "completed"}),
        )
        .await
        .unwrap()
    else {
        panic!("a cancelled record is closed");
    };
    assert_eq!(current.raw_response["status"], "cancelled");
}

#[tokio::test]
async fn find_response_by_output_item_matches_an_output_item_id() {
    let store = MemoryResponseStorage::new();

    let mut response = StoredResponse::new(None);
    response.input = json!([{"type": "message", "role": "user", "content": "hi"}]);
    response.raw_response = json!({
        "id": "resp_1",
        "output": [
            {"type": "reasoning", "id": "rs_1", "summary": []},
            {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
             "content": [{"type": "output_text", "text": "hello", "annotations": []}]}
        ]
    });
    let response_id = store.store_response(response).await.unwrap();

    let found = store.find_response_by_output_item("msg_1").await.unwrap();
    assert_eq!(found.map(|r| r.id), Some(response_id.clone()));
    let found = store.find_response_by_output_item("rs_1").await.unwrap();
    assert_eq!(found.map(|r| r.id), Some(response_id));
    assert!(store
        .find_response_by_output_item("msg_unknown")
        .await
        .unwrap()
        .is_none());
}

#[tokio::test]
async fn test_memory_store_basic() {
    let store = MemoryResponseStorage::new();

    // Store a response
    let mut response = StoredResponse::new(None);
    response.input = json!("Hello");
    response.raw_response = json!({"output": "Hi there!"});
    let response_id = store.store_response(response).await.unwrap();

    // Retrieve it
    let retrieved = store.get_response(&response_id).await.unwrap();
    assert!(retrieved.is_some());
    assert_eq!(retrieved.unwrap().input, json!("Hello"));

    // Delete it
    store.delete_response(&response_id).await.unwrap();
    let deleted = store.get_response(&response_id).await.unwrap();
    assert!(deleted.is_none());
}

#[tokio::test]
async fn test_response_chain() {
    let store = MemoryResponseStorage::new();

    // Create a chain of responses
    let mut response1 = StoredResponse::new(None);
    response1.input = json!("First");
    response1.raw_response = json!({"output": "First response"});
    let id1 = store.store_response(response1).await.unwrap();

    let mut response2 = StoredResponse::new(Some(id1.clone()));
    response2.input = json!("Second");
    response2.raw_response = json!({"output": "Second response"});
    let id2 = store.store_response(response2).await.unwrap();

    let mut response3 = StoredResponse::new(Some(id2.clone()));
    response3.input = json!("Third");
    response3.raw_response = json!({"output": "Third response"});
    let id3 = store.store_response(response3).await.unwrap();

    // Get the chain
    let chain = store.get_response_chain(&id3, None).await.unwrap();
    assert_eq!(chain.responses.len(), 3);
    assert_eq!(chain.responses[0].input, json!("First"));
    assert_eq!(chain.responses[1].input, json!("Second"));
    assert_eq!(chain.responses[2].input, json!("Third"));

    let limited_chain = store.get_response_chain(&id3, Some(2)).await.unwrap();
    assert_eq!(limited_chain.responses.len(), 2);
    assert_eq!(limited_chain.responses[0].input, json!("Second"));
    assert_eq!(limited_chain.responses[1].input, json!("Third"));
}

#[tokio::test]
async fn a_chain_walk_shares_the_stored_records_and_a_status_write_leaves_them_as_read() {
    let store = MemoryResponseStorage::new();
    let mut first = StoredResponse::new(None);
    first.input = json!("First");
    first.raw_response = json!({"status": "completed", "output": []});
    let id1 = store.store_response(first).await.unwrap();
    let mut second = StoredResponse::new(Some(id1.clone()));
    second.raw_response = json!({"status": "in_progress", "output": []});
    let id2 = store.store_response(second).await.unwrap();

    let chain = store.get_response_chain(&id2, None).await.unwrap();
    assert_eq!(chain.responses.len(), 2);
    // The chain holds the store's own records: a second reference each, no copy.
    assert_eq!(Arc::strong_count(&chain.responses[0]), 2);
    assert_eq!(Arc::strong_count(&chain.responses[1]), 2);

    // A status write on a record the chain is reading: the store moves on, the chain keeps
    // the object it was given, as it did when it held a copy.
    let written = store
        .update_response_object_if_open(
            &id2,
            json!({"status": "completed", "output": [{"id": "msg_1"}]}),
        )
        .await
        .unwrap();
    assert!(matches!(written, ConditionalStore::Stored));
    assert_eq!(chain.responses[1].raw_response["status"], "in_progress");
    let stored = store.get_response(&id2).await.unwrap().unwrap();
    assert_eq!(stored.raw_response["status"], "completed");
    drop(chain);
    let chain = store.get_response_chain(&id2, None).await.unwrap();
    assert_eq!(chain.responses[1].raw_response["output"][0]["id"], "msg_1");
    assert_eq!(Arc::strong_count(&chain.responses[1]), 2);
}

#[tokio::test]
async fn test_user_responses() {
    let store = MemoryResponseStorage::new();

    // Store responses for different users
    let mut response1 = StoredResponse::new(None);
    response1.input = json!("User1 message");
    response1.safety_identifier = Some("user1".to_string());
    store.store_response(response1).await.unwrap();

    let mut response2 = StoredResponse::new(None);
    response2.input = json!("Another user1 message");
    response2.safety_identifier = Some("user1".to_string());
    store.store_response(response2).await.unwrap();

    let mut response3 = StoredResponse::new(None);
    response3.input = json!("User2 message");
    response3.safety_identifier = Some("user2".to_string());
    store.store_response(response3).await.unwrap();

    // List user1's responses
    let user1_responses = store
        .list_identifier_responses("user1", None, None)
        .await
        .unwrap();
    assert_eq!(user1_responses.len(), 2);

    // List user2's responses
    let user2_responses = store
        .list_identifier_responses("user2", None, None)
        .await
        .unwrap();
    assert_eq!(user2_responses.len(), 1);

    // Delete user1's responses
    let deleted_count = store
        .delete_identifier_responses("user1", None)
        .await
        .unwrap();
    assert_eq!(deleted_count, 2);

    let user1_responses_after = store
        .list_identifier_responses("user1", None, None)
        .await
        .unwrap();
    assert_eq!(user1_responses_after.len(), 0);

    // User2's responses should still be there
    let user2_responses_after = store
        .list_identifier_responses("user2", None, None)
        .await
        .unwrap();
    assert_eq!(user2_responses_after.len(), 1);
}

/// A record keeps the tenant it was stored under, and the listing and the
/// deletion by safety identifier see only the records of the caller's
/// tenant (plus those stored under none, as before).
#[tokio::test]
async fn the_identifier_listing_and_deletion_are_scoped_to_the_callers_tenant() {
    let store = MemoryResponseStorage::new();
    let mut of_a = StoredResponse::new(None);
    of_a.safety_identifier = Some("user-1".to_string());
    of_a.tenant = Some("header:a".to_string());
    let id_a = store.store_response(of_a).await.unwrap();
    let mut of_b = StoredResponse::new(None);
    of_b.safety_identifier = Some("user-1".to_string());
    of_b.tenant = Some("header:b".to_string());
    store.store_response(of_b).await.unwrap();
    let mut of_nobody = StoredResponse::new(None);
    of_nobody.safety_identifier = Some("user-1".to_string());
    let id_nobody = store.store_response(of_nobody).await.unwrap();

    let stored = store.get_response(&id_a).await.unwrap().unwrap();
    assert_eq!(stored.tenant.as_deref(), Some("header:a"));

    let ids =
        |responses: Vec<StoredResponse>| responses.into_iter().map(|r| r.id).collect::<Vec<_>>();
    let listed = store
        .list_identifier_responses("user-1", Some("header:a"), None)
        .await
        .unwrap();
    assert_eq!(listed.len(), 2, "a's record and the untenanted one");
    assert!(ids(listed).iter().all(|id| *id == id_a || *id == id_nobody));
    let listed = store
        .list_identifier_responses("user-1", None, None)
        .await
        .unwrap();
    assert_eq!(
        ids(listed),
        vec![id_nobody.clone()],
        "no tenant: the untenanted record only"
    );

    // a's deletion takes a's record and the untenanted one; b's stays listed for b.
    let deleted = store
        .delete_identifier_responses("user-1", Some("header:a"))
        .await
        .unwrap();
    assert_eq!(deleted, 2);
    assert!(store.get_response(&id_a).await.unwrap().is_none());
    let left = store
        .list_identifier_responses("user-1", Some("header:b"), None)
        .await
        .unwrap();
    assert_eq!(left.len(), 1);
    assert_eq!(left[0].tenant.as_deref(), Some("header:b"));
    assert_eq!(
        store.stats().identifier_count,
        1,
        "the index entry stays for b"
    );
}

#[tokio::test]
async fn test_memory_store_stats() {
    let store = MemoryResponseStorage::new();

    let mut response1 = StoredResponse::new(None);
    response1.input = json!("Test1");
    response1.safety_identifier = Some("user1".to_string());
    store.store_response(response1).await.unwrap();

    let mut response2 = StoredResponse::new(None);
    response2.input = json!("Test2");
    response2.safety_identifier = Some("user2".to_string());
    store.store_response(response2).await.unwrap();

    let stats = store.stats();
    assert_eq!(stats.response_count, 2);
    assert_eq!(stats.identifier_count, 2);
}

/// The default store keeps at most 10,000 responses: the oldest go.
#[tokio::test]
async fn the_default_store_keeps_at_most_ten_thousand_responses() {
    let store = MemoryResponseStorage::new();
    let mut first = None;
    for i in 0..10_001 {
        let mut response = StoredResponse::new(None);
        response.input = json!(format!("request {i}"));
        let id = store.store_response(response).await.unwrap();
        first.get_or_insert(id);
    }
    assert_eq!(store.stats().response_count, 10_000);
    assert!(
        store.get_response(&first.unwrap()).await.unwrap().is_none(),
        "the oldest record went"
    );
}

/// The default store keeps at most 100,000 conversation items.
#[tokio::test]
async fn the_default_store_keeps_at_most_one_hundred_thousand_items() {
    let store = MemoryConversationItemStorage::new();
    let conv: ConversationId = "conv_bound".into();
    let mut first = None;
    for _ in 0..100_001 {
        let item = store
            .create_item(make_item("message", Some("user"), json!([])))
            .await
            .unwrap();
        store.link_item(&conv, &item.id, Utc::now()).await.unwrap();
        first.get_or_insert(item.id);
    }
    let first = first.unwrap();
    assert!(
        store.get_item(&first).await.unwrap().is_none(),
        "the oldest item went"
    );
    assert!(
        !store.is_item_linked(&conv, &first).await.unwrap(),
        "and left the conversation"
    );
    let listed = store
        .list_items(
            &conv,
            ListParams {
                limit: 1_000_000,
                order: SortOrder::Asc,
                after: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(listed.len(), 100_000);
}

/// A configured count bound evicts the oldest records on every write; a
/// record deleted by a client is no longer counted.
#[tokio::test]
async fn the_response_bound_evicts_the_oldest_records_on_write() {
    let config = MemoryConfig {
        max_responses: 2,
        max_items: 1,
        retention_secs: None,
    };
    let store = MemoryResponseStorage::with_config(&config);
    let mut ids = Vec::new();
    for i in 0..3 {
        let mut response = StoredResponse::new(None);
        response.safety_identifier = Some("user-1".to_string());
        response.input = json!(i);
        ids.push(store.store_response(response).await.unwrap());
    }
    assert!(store.get_response(&ids[0]).await.unwrap().is_none());
    assert!(store.get_response(&ids[1]).await.unwrap().is_some());
    assert!(store.get_response(&ids[2]).await.unwrap().is_some());
    assert_eq!(store.stored_record_count(), Some(2));
    // The index follows: the evicted record is not listed.
    let listed = store
        .list_identifier_responses("user-1", None, None)
        .await
        .unwrap();
    assert_eq!(listed.len(), 2);
    // A record re-stored under its id keeps its place: it is not younger.
    let mut again = StoredResponse::new(None);
    again.id = ids[1].clone();
    again.input = json!("again");
    store.store_response(again).await.unwrap();
    assert_eq!(store.stored_record_count(), Some(2));
    let mut fourth = StoredResponse::new(None);
    fourth.input = json!(4);
    let fourth = store.store_response(fourth).await.unwrap();
    assert!(
        store.get_response(&ids[1]).await.unwrap().is_none(),
        "the re-stored record was still the oldest"
    );
    assert!(store.get_response(&fourth).await.unwrap().is_some());
    // A deleted record leaves room: its id in the order is skipped.
    store.delete_response(&ids[2]).await.unwrap();
    let mut fifth = StoredResponse::new(None);
    fifth.input = json!(5);
    let fifth = store.store_response(fifth).await.unwrap();
    assert!(store.get_response(&fourth).await.unwrap().is_some());
    assert!(store.get_response(&fifth).await.unwrap().is_some());
    assert_eq!(store.stored_record_count(), Some(2));
}

/// The retention drops the records older than it, at the time it is
/// checked against; the newer ones stay.
#[tokio::test]
async fn the_retention_evicts_the_records_older_than_it() {
    let config = MemoryConfig {
        max_responses: 1_000,
        max_items: 1_000,
        retention_secs: Some(60),
    };
    let responses = MemoryResponseStorage::with_config(&config);
    let old = responses
        .store_response(StoredResponse::new(None))
        .await
        .unwrap();
    let items = MemoryConversationItemStorage::with_config(&config);
    let conv: ConversationId = "conv_retention".into();
    let old_item = items
        .create_item(make_item("message", Some("user"), json!([])))
        .await
        .unwrap();
    items
        .link_item(&conv, &old_item.id, Utc::now())
        .await
        .unwrap();
    let conversations = MemoryConversationStorage::with_config(&config);
    let old_conversation = conversations
        .create_conversation(NewConversation::default())
        .await
        .unwrap();

    // Fifty-nine seconds later nothing goes; sixty-one seconds later everything does.
    let later = Utc::now() + TimeDelta::seconds(59);
    assert_eq!(responses.evict_at(later), 0);
    assert_eq!(items.evict_at(later), 0);
    assert_eq!(conversations.evict_at(later), 0);
    let later = Utc::now() + TimeDelta::seconds(61);
    assert_eq!(responses.evict_at(later), 1);
    assert_eq!(items.evict_at(later), 1);
    assert_eq!(conversations.evict_at(later), 1);
    assert!(responses.get_response(&old).await.unwrap().is_none());
    assert!(items.get_item(&old_item.id).await.unwrap().is_none());
    assert!(!items.is_item_linked(&conv, &old_item.id).await.unwrap());
    assert!(conversations
        .get_conversation(&old_conversation.id)
        .await
        .unwrap()
        .is_none());
    assert_eq!(responses.stored_record_count(), Some(0));
    assert_eq!(items.stored_record_count(), Some(0));
    assert_eq!(conversations.stored_record_count(), Some(0));
}

/// An evicted item leaves every conversation that listed it; the counts
/// the gauges read follow the stores.
#[tokio::test]
async fn an_evicted_item_leaves_every_conversation_and_the_counts_follow() {
    let config = MemoryConfig {
        max_responses: 10,
        max_items: 2,
        retention_secs: None,
    };
    let store = MemoryConversationItemStorage::with_config(&config);
    let a: ConversationId = "conv_a".into();
    let b: ConversationId = "conv_b".into();
    let shared = store
        .create_item(make_item("message", Some("user"), json!([])))
        .await
        .unwrap();
    store.link_item(&a, &shared.id, Utc::now()).await.unwrap();
    store.link_item(&b, &shared.id, Utc::now()).await.unwrap();
    assert_eq!(store.stored_record_count(), Some(1));
    for _ in 0..2 {
        let item = store
            .create_item(make_item("message", Some("user"), json!([])))
            .await
            .unwrap();
        store.link_item(&a, &item.id, Utc::now()).await.unwrap();
    }
    assert_eq!(store.stored_record_count(), Some(2));
    assert!(store.get_item(&shared.id).await.unwrap().is_none());
    assert!(!store.is_item_linked(&a, &shared.id).await.unwrap());
    assert!(!store.is_item_linked(&b, &shared.id).await.unwrap());
    let params = |order| ListParams {
        limit: 10,
        order,
        after: None,
    };
    assert_eq!(
        store
            .list_items(&a, params(SortOrder::Asc))
            .await
            .unwrap()
            .len(),
        2
    );
    assert!(store
        .list_items(&b, params(SortOrder::Asc))
        .await
        .unwrap()
        .is_empty());
}

/// A link is written only for an item the store holds: the bound may have
/// dropped the item since its create, and a link without its item would
/// never be removed.
#[tokio::test]
async fn a_link_is_written_only_for_an_item_the_store_holds() {
    let config = MemoryConfig {
        max_responses: 10,
        max_items: 1,
        retention_secs: None,
    };
    let store = MemoryConversationItemStorage::with_config(&config);
    let conversation: ConversationId = "conv_a".into();
    let first = store
        .create_item(make_item("message", Some("user"), json!([])))
        .await
        .unwrap();
    // The second create drops the first: the bound is one item.
    let second = store
        .create_item(make_item("message", Some("user"), json!([])))
        .await
        .unwrap();
    let now = Utc::now();
    store
        .link_items(
            &conversation,
            &[
                (first.id.clone(), now),
                (second.id.clone(), now + TimeDelta::microseconds(1)),
            ],
        )
        .await
        .unwrap();
    assert!(!store
        .is_item_linked(&conversation, &first.id)
        .await
        .unwrap());
    assert!(store
        .is_item_linked(&conversation, &second.id)
        .await
        .unwrap());
}

/// A batch create keeps and answers what a create of each item in turn does:
/// with room for one item and `a` stored, the batch `[b, a again]` drops `a`
/// as `b` goes in, then stores the new `a` and drops `b`.
#[tokio::test]
async fn a_batch_create_keeps_what_creating_its_items_in_turn_keeps() {
    let config = MemoryConfig {
        max_responses: 10,
        max_items: 1,
        retention_secs: None,
    };
    let item = |id: &str, text: &str| NewConversationItem {
        id: Some(ConversationItemId::from(id)),
        ..make_item("message", Some("user"), json!(text))
    };
    let in_turn = MemoryConversationItemStorage::with_config(&config);
    let batched = MemoryConversationItemStorage::with_config(&config);
    for store in [&in_turn, &batched] {
        store.create_item(item("msg_a", "first")).await.unwrap();
    }

    let mut answered_in_turn = Vec::new();
    for new_item in [item("msg_b", "b"), item("msg_a", "again")] {
        answered_in_turn.push(in_turn.create_item(new_item).await.unwrap());
    }
    let answered_batched = batched
        .create_items(vec![item("msg_b", "b"), item("msg_a", "again")])
        .await
        .unwrap();

    let contents = |items: &[ConversationItem]| -> Vec<(String, serde_json::Value)> {
        items
            .iter()
            .map(|item| (item.id.0.clone(), item.content.clone()))
            .collect()
    };
    assert_eq!(contents(&answered_batched), contents(&answered_in_turn));
    assert_eq!(
        contents(&answered_batched),
        [
            ("msg_b".to_string(), json!("b")),
            ("msg_a".to_string(), json!("again"))
        ]
    );
    let (a, b) = (
        ConversationItemId::from("msg_a"),
        ConversationItemId::from("msg_b"),
    );
    for store in [&in_turn, &batched] {
        assert!(
            store.get_item(&b).await.unwrap().is_none(),
            "b went for the new a"
        );
        assert_eq!(
            store.get_item(&a).await.unwrap().map(|item| item.content),
            Some(json!("again"))
        );
        assert_eq!(store.stored_record_count(), Some(1));
    }
}

/// A batch that takes an id twice while its first item is held answers that
/// first item both times and keeps it, as two creates in turn do.
#[tokio::test]
async fn a_batch_that_takes_an_id_twice_answers_and_keeps_its_first_item() {
    let item = |text: &str| NewConversationItem {
        id: Some(ConversationItemId::from("msg_x")),
        ..make_item("message", Some("user"), json!(text))
    };
    let in_turn = MemoryConversationItemStorage::new();
    let batched = MemoryConversationItemStorage::new();

    let mut answered_in_turn = Vec::new();
    for new_item in [item("one"), item("two")] {
        answered_in_turn.push(in_turn.create_item(new_item).await.unwrap().content);
    }
    let answered_batched: Vec<serde_json::Value> = batched
        .create_items(vec![item("one"), item("two")])
        .await
        .unwrap()
        .into_iter()
        .map(|item| item.content)
        .collect();

    assert_eq!(answered_batched, answered_in_turn);
    assert_eq!(answered_batched, [json!("one"), json!("one")]);
    let x = ConversationItemId::from("msg_x");
    for store in [&in_turn, &batched] {
        assert_eq!(
            store.get_item(&x).await.unwrap().map(|item| item.content),
            Some(json!("one"))
        );
        assert_eq!(store.stored_record_count(), Some(1));
    }
}

#[tokio::test]
async fn test_conversation_item_storage_clone_shares_state() {
    let store = MemoryConversationItemStorage::new();
    let clone = store.clone();

    // Write through original
    let item = store
        .create_item(make_item("message", Some("user"), json!([])))
        .await
        .unwrap();

    // Read through clone — should see the same item
    let found = clone.get_item(&item.id).await.unwrap();
    assert!(found.is_some());
    assert_eq!(found.unwrap().id, item.id);
}

// ========================================================================
// MemoryConversationStorage Tests
// ========================================================================

#[tokio::test]
async fn test_conversation_create_generates_id() {
    let store = MemoryConversationStorage::new();
    let conv = store
        .create_conversation(NewConversation::default())
        .await
        .expect("create_conversation should succeed");
    assert!(
        conv.id.0.starts_with("conv_"),
        "generated ID should have conv_ prefix"
    );
}

#[tokio::test]
async fn test_conversation_create_with_custom_id() {
    let store = MemoryConversationStorage::new();
    let input = NewConversation {
        id: Some(ConversationId::from("conv_my_custom")),
        metadata: None,
        tenant: None,
    };
    let conv = store
        .create_conversation(input)
        .await
        .expect("create_conversation should succeed");
    assert_eq!(conv.id.0, "conv_my_custom");
}

#[tokio::test]
async fn test_conversation_create_preserves_metadata() {
    let store = MemoryConversationStorage::new();
    let mut metadata = serde_json::Map::new();
    metadata.insert("key".to_string(), json!("value"));
    metadata.insert("count".to_string(), json!(42));

    let input = NewConversation {
        id: None,
        metadata: Some(metadata.clone()),
        tenant: None,
    };
    let conv = store
        .create_conversation(input)
        .await
        .expect("create_conversation should succeed");
    let stored_metadata = conv.metadata.expect("metadata should be present");
    assert_eq!(stored_metadata["key"], json!("value"));
    assert_eq!(stored_metadata["count"], json!(42));
}

#[tokio::test]
async fn test_conversation_get_nonexistent_returns_none() {
    let store = MemoryConversationStorage::new();
    let result = store
        .get_conversation(&ConversationId::from("conv_does_not_exist"))
        .await
        .expect("get_conversation should succeed");
    assert!(result.is_none());
}

#[tokio::test]
async fn test_conversation_get_returns_stored() {
    let store = MemoryConversationStorage::new();
    let conv = store
        .create_conversation(NewConversation {
            id: Some(ConversationId::from("conv_stored")),
            metadata: None,
            tenant: None,
        })
        .await
        .expect("create_conversation should succeed");

    let retrieved = store
        .get_conversation(&conv.id)
        .await
        .expect("get_conversation should succeed")
        .expect("conversation should exist");
    assert_eq!(retrieved.id, conv.id);
    assert_eq!(retrieved.created_at, conv.created_at);
}

#[tokio::test]
async fn test_conversation_update_metadata() {
    let store = MemoryConversationStorage::new();
    let conv = store
        .create_conversation(NewConversation {
            id: Some(ConversationId::from("conv_update")),
            metadata: None,
            tenant: None,
        })
        .await
        .expect("create_conversation should succeed");

    // Update with new metadata
    let mut new_metadata = serde_json::Map::new();
    new_metadata.insert("updated".to_string(), json!(true));

    let updated = store
        .update_conversation(&conv.id, Some(new_metadata))
        .await
        .expect("update_conversation should succeed")
        .expect("conversation should exist for update");
    let meta = updated
        .metadata
        .expect("metadata should be present after update");
    assert_eq!(meta["updated"], json!(true));

    // Verify the update persists on subsequent get
    let fetched = store
        .get_conversation(&conv.id)
        .await
        .expect("get_conversation should succeed")
        .expect("conversation should still exist");
    let fetched_meta = fetched.metadata.expect("metadata should persist");
    assert_eq!(fetched_meta["updated"], json!(true));
}

#[tokio::test]
async fn test_conversation_update_nonexistent_returns_none() {
    let store = MemoryConversationStorage::new();
    let result = store
        .update_conversation(&ConversationId::from("conv_ghost"), None)
        .await
        .expect("update_conversation should succeed");
    assert!(result.is_none());
}

#[tokio::test]
async fn test_conversation_delete_removes() {
    let store = MemoryConversationStorage::new();
    let conv = store
        .create_conversation(NewConversation {
            id: Some(ConversationId::from("conv_to_delete")),
            metadata: None,
            tenant: None,
        })
        .await
        .expect("create_conversation should succeed");

    let deleted = store
        .delete_conversation(&conv.id)
        .await
        .expect("delete_conversation should succeed");
    assert!(
        deleted,
        "delete should return true for existing conversation"
    );

    let after = store
        .get_conversation(&conv.id)
        .await
        .expect("get_conversation should succeed");
    assert!(after.is_none(), "conversation should be gone after delete");
}

#[tokio::test]
async fn test_conversation_delete_nonexistent_returns_false() {
    let store = MemoryConversationStorage::new();
    let deleted = store
        .delete_conversation(&ConversationId::from("conv_never_existed"))
        .await
        .expect("delete_conversation should succeed");
    assert!(
        !deleted,
        "delete should return false for non-existent conversation"
    );
}

#[tokio::test]
async fn test_multiple_conversations_coexist() {
    let store = MemoryConversationStorage::new();

    let conv1 = store
        .create_conversation(NewConversation {
            id: Some(ConversationId::from("conv_alpha")),
            metadata: None,
            tenant: None,
        })
        .await
        .expect("create conv1 should succeed");

    let conv2 = store
        .create_conversation(NewConversation {
            id: Some(ConversationId::from("conv_beta")),
            metadata: None,
            tenant: None,
        })
        .await
        .expect("create conv2 should succeed");

    // Both should be retrievable
    let got1 = store
        .get_conversation(&conv1.id)
        .await
        .expect("get conv1 should succeed")
        .expect("conv1 should exist");
    let got2 = store
        .get_conversation(&conv2.id)
        .await
        .expect("get conv2 should succeed")
        .expect("conv2 should exist");

    assert_eq!(got1.id.0, "conv_alpha");
    assert_eq!(got2.id.0, "conv_beta");

    // Deleting one doesn't affect the other
    store
        .delete_conversation(&conv1.id)
        .await
        .expect("delete conv1 should succeed");

    assert!(store
        .get_conversation(&conv1.id)
        .await
        .expect("get should succeed")
        .is_none());
    assert!(store
        .get_conversation(&conv2.id)
        .await
        .expect("get should succeed")
        .is_some());
}

#[tokio::test]
async fn test_delete_item_unlinks_but_preserves_item() {
    let store = MemoryConversationItemStorage::new();
    let conv: ConversationId = "conv_del".into();

    let item = store
        .create_item(make_item("message", Some("user"), json!([])))
        .await
        .unwrap();
    let t = Utc::now();
    store.link_item(&conv, &item.id, t).await.unwrap();

    // Item is linked
    assert!(store.is_item_linked(&conv, &item.id).await.unwrap());

    // Delete (unlink)
    store.delete_item(&conv, &item.id).await.unwrap();

    // No longer linked
    assert!(!store.is_item_linked(&conv, &item.id).await.unwrap());

    // But item data itself is still retrievable
    assert!(store.get_item(&item.id).await.unwrap().is_some());
}

#[tokio::test]
async fn relinking_an_item_keeps_one_link_so_it_lists_once_and_delete_removes_it() {
    let store = MemoryConversationItemStorage::new();
    let conv: ConversationId = "conv_relink".into();
    let mut ids = Vec::new();
    for id in ["msg_a", "msg_b"] {
        let mut item = make_item("message", Some("user"), json!([]));
        item.id = Some(ConversationItemId::from(id));
        ids.push(store.create_item(item).await.unwrap().id);
    }
    let base = Utc.timestamp_opt(1_700_000_000, 0).single().unwrap();
    let at = |seconds: i64| base + TimeDelta::seconds(seconds);
    store.link_item(&conv, &ids[0], at(0)).await.unwrap();
    store.link_item(&conv, &ids[1], at(1)).await.unwrap();

    // The first item linked again, later, through both link paths: it moves to the new
    // stamp instead of being listed under the old one as well.
    store.link_item(&conv, &ids[0], at(2)).await.unwrap();
    store
        .link_items(&conv, &[(ids[0].clone(), at(3))])
        .await
        .unwrap();

    let list = |order: SortOrder| {
        let store = store.clone();
        let conv = conv.clone();
        let params = ListParams {
            limit: 10,
            order,
            after: None,
        };
        async move {
            store
                .list_items(&conv, params)
                .await
                .unwrap()
                .into_iter()
                .map(|item| item.id.0)
                .collect::<Vec<_>>()
        }
    };
    assert_eq!(list(SortOrder::Asc).await, ["msg_b", "msg_a"]);
    assert_eq!(list(SortOrder::Desc).await, ["msg_a", "msg_b"]);

    // One link per item: the delete takes the item out of the conversation entirely.
    store.delete_item(&conv, &ids[0]).await.unwrap();
    assert!(!store.is_item_linked(&conv, &ids[0]).await.unwrap());
    assert_eq!(list(SortOrder::Asc).await, ["msg_b"]);
}

/// An id stored again after a delete is a new record: the entry its
/// predecessor left in the order stands for nothing, so it drops no one.
#[tokio::test]
async fn a_reused_id_is_not_evicted_by_the_entry_its_predecessor_left() {
    let config = MemoryConfig {
        max_responses: 2,
        max_items: 1,
        retention_secs: None,
    };
    let store = MemoryResponseStorage::with_config(&config);
    let a: ResponseId = "resp_a".into();
    let b: ResponseId = "resp_b".into();
    let mut first = StoredResponse::new(None);
    first.id = a.clone();
    store.store_response(first).await.unwrap();
    let mut second = StoredResponse::new(None);
    second.id = b.clone();
    store.store_response(second).await.unwrap();
    store.delete_response(&a).await.unwrap();
    let mut again = StoredResponse::new(None);
    again.id = a.clone();
    again.input = json!("again");
    store.store_response(again).await.unwrap();
    // Over the bound: the oldest live record (b) goes, not the re-stored a
    // behind the stale entry of its predecessor.
    let third = store
        .store_response(StoredResponse::new(None))
        .await
        .unwrap();
    assert!(
        store.get_response(&b).await.unwrap().is_none(),
        "b was the oldest"
    );
    assert_eq!(
        store.get_response(&a).await.unwrap().map(|r| r.input),
        Some(json!("again"))
    );
    assert!(store.get_response(&third).await.unwrap().is_some());
    assert_eq!(store.stored_record_count(), Some(2));
}

/// A background response still running is passed over by the count bound
/// (its client is still to read it); once terminal it goes like any other.
#[tokio::test]
async fn a_running_background_response_is_not_dropped_by_the_count_bound() {
    let config = MemoryConfig {
        max_responses: 2,
        max_items: 1,
        retention_secs: None,
    };
    let store = MemoryResponseStorage::with_config(&config);
    let running: ResponseId = "resp_bg".into();
    let mut queued = StoredResponse::new(None);
    queued.id = running.clone();
    queued.raw_response = json!({"id": "resp_bg", "status": "queued"});
    store.store_response(queued).await.unwrap();
    let mut done = Vec::new();
    for i in 0..3 {
        let mut response = StoredResponse::new(None);
        response.raw_response = json!({"status": "completed", "n": i});
        done.push(store.store_response(response).await.unwrap());
    }
    assert!(
        store.get_response(&running).await.unwrap().is_some(),
        "the queued record outlived three stores past the bound"
    );
    assert!(store.get_response(&done[0]).await.unwrap().is_none());
    assert!(store.get_response(&done[1]).await.unwrap().is_none());
    assert!(store.get_response(&done[2]).await.unwrap().is_some());
    assert_eq!(store.stored_record_count(), Some(2));
    // Terminal now: the next write past the bound drops it (it is the oldest).
    let mut completed = StoredResponse::new(None);
    completed.id = running.clone();
    completed.raw_response = json!({"id": "resp_bg", "status": "completed"});
    store.store_response(completed).await.unwrap();
    store
        .store_response(StoredResponse::new(None))
        .await
        .unwrap();
    assert!(store.get_response(&running).await.unwrap().is_none());
    assert_eq!(store.stored_record_count(), Some(2));
    // A store of running responses only: the pass ends, the bound yields.
    let store = MemoryResponseStorage::with_config(&config);
    for i in 0..4 {
        let mut response = StoredResponse::new(None);
        response.raw_response = json!({"status": "in_progress", "n": i});
        store.store_response(response).await.unwrap();
    }
    assert_eq!(store.stored_record_count(), Some(4));
}

/// Deletes leave entries behind in the order; they are compacted away, so
/// a store-then-delete workload under no retention does not grow it.
#[tokio::test]
async fn the_order_is_compacted_when_deletes_leave_entries_behind() {
    let config = MemoryConfig {
        max_responses: 10_000,
        max_items: 1,
        retention_secs: None,
    };
    let store = MemoryResponseStorage::with_config(&config);
    for _ in 0..1_000 {
        let id = store
            .store_response(StoredResponse::new(None))
            .await
            .unwrap();
        store.delete_response(&id).await.unwrap();
    }
    assert_eq!(store.stored_record_count(), Some(0));
    assert!(
        store.order_len() <= 128,
        "{} entries left",
        store.order_len()
    );
    let conversations = MemoryConversationStorage::with_config(&config);
    for _ in 0..1_000 {
        let conversation = conversations
            .create_conversation(NewConversation::default())
            .await
            .unwrap();
        conversations
            .delete_conversation(&conversation.id)
            .await
            .unwrap();
    }
    assert_eq!(conversations.stored_record_count(), Some(0));
    assert!(conversations.inner.read().order.queue.len() <= 128);
}

/// A conversation's retention counts from its last use: a read or an
/// update moves its stamp, so one in use outlives one created with it.
#[tokio::test]
async fn a_conversation_in_use_outlives_the_retention_counted_from_its_creation() {
    let config = MemoryConfig {
        max_responses: 10,
        max_items: 10,
        retention_secs: Some(3_600),
    };
    let conversations = MemoryConversationStorage::with_config(&config);
    let idle = conversations
        .create_conversation(NewConversation::default())
        .await
        .unwrap();
    let used = conversations
        .create_conversation(NewConversation::default())
        .await
        .unwrap();
    let created = conversations.stamp_of(&used.id).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(5));
    assert!(conversations
        .get_conversation(&used.id)
        .await
        .unwrap()
        .is_some());
    let read = conversations.stamp_of(&used.id).unwrap();
    assert!(read > created, "the read moved the stamp");
    std::thread::sleep(std::time::Duration::from_millis(5));
    conversations
        .update_conversation(&used.id, None)
        .await
        .unwrap();
    let updated = conversations.stamp_of(&used.id).unwrap();
    assert!(updated > read, "the update moved the stamp");
    // An hour after the used one's creation the idle one (created before
    // it) goes; the used one stays until an hour after its last use.
    assert_eq!(
        conversations.evict_at(created + TimeDelta::seconds(3_600)),
        1
    );
    assert!(conversations
        .get_conversation(&idle.id)
        .await
        .unwrap()
        .is_none());
    assert!(conversations
        .get_conversation(&used.id)
        .await
        .unwrap()
        .is_some());
    let last = conversations.stamp_of(&used.id).unwrap();
    assert_eq!(conversations.evict_at(last + TimeDelta::seconds(3_600)), 1);
    assert_eq!(conversations.stored_record_count(), Some(0));
}

/// A read or an update of a conversation moves its entry and leaves one
/// behind; those are compacted away too, so a read-heavy workload under
/// no retention does not grow the order.
#[tokio::test]
async fn the_order_is_compacted_when_touches_leave_entries_behind() {
    let config = MemoryConfig {
        max_responses: 10_000,
        max_items: 1,
        retention_secs: None,
    };
    let conversations = MemoryConversationStorage::with_config(&config);
    let conversation = conversations
        .create_conversation(NewConversation::default())
        .await
        .unwrap();
    for _ in 0..1_000 {
        assert!(conversations
            .get_conversation(&conversation.id)
            .await
            .unwrap()
            .is_some());
    }
    assert_eq!(conversations.stored_record_count(), Some(1));
    assert!(
        conversations.inner.read().order.queue.len() <= 128,
        "{} entries left",
        conversations.inner.read().order.queue.len()
    );
}

/// A running background response the count bound passes over keeps the
/// stamp it was stored with, so the retention drops it when that passes,
/// not a retention after the last pass that kept it.
#[tokio::test]
async fn a_running_response_passed_over_keeps_its_stamp_for_the_retention() {
    let config = MemoryConfig {
        max_responses: 1,
        max_items: 1,
        retention_secs: Some(3_600),
    };
    let store = MemoryResponseStorage::with_config(&config);
    let stored_at = Utc::now();
    for id in ["resp_bg_1", "resp_bg_2"] {
        let mut queued = StoredResponse::new(None);
        queued.id = id.into();
        queued.raw_response = json!({"id": id, "status": "queued"});
        store.store_response(queued).await.unwrap();
    }
    // Over the bound and both running: a pass half-way through the
    // retention keeps both.
    assert_eq!(store.evict_at(stored_at + TimeDelta::seconds(1_800)), 0);
    assert_eq!(store.stored_record_count(), Some(2));
    // The retention counted from the store drops them, running or not.
    assert_eq!(store.evict_at(stored_at + TimeDelta::seconds(3_601)), 2);
    assert_eq!(store.stored_record_count(), Some(0));
}

/// The unstored-response sweep removes through the one remover: the order
/// holds no live entry for a swept record, the entries left behind are
/// compacted away, and an emptied identifier index entry goes with it.
#[tokio::test]
async fn the_unstored_sweep_leaves_no_order_entry_behind() {
    let config = MemoryConfig {
        max_responses: 10_000,
        max_items: 1,
        retention_secs: None,
    };
    let store = MemoryResponseStorage::with_config(&config);
    let cutoff = Utc::now();
    let past = cutoff.timestamp() - 60;
    for i in 0..1_000 {
        let mut response = StoredResponse::new(None);
        response.safety_identifier = Some(format!("user-{}", i % 10));
        response.raw_response =
            json!({"status": "completed", "store": false, "completed_at": past});
        store.store_response(response).await.unwrap();
    }
    assert_eq!(
        store.delete_unstored_older_than(cutoff).await.unwrap(),
        1_000
    );
    assert_eq!(store.stored_record_count(), Some(0));
    assert_eq!(store.stats().identifier_count, 0);
    assert!(store.store.read().order.live.is_empty());
    assert!(
        store.order_len() <= 128,
        "{} entries left",
        store.order_len()
    );
}

/// A store whose retention passed for many responses of one safety identifier
/// drops them in a pass that reads the list of that identifier a fixed number
/// of times over, whatever the count of the responses.
#[tokio::test]
async fn an_eviction_reads_the_list_of_an_identifier_a_fixed_number_of_times_over() {
    for count in [256usize, 1_024, 4_096] {
        let store = MemoryResponseStorage::with_config(&MemoryConfig {
            max_responses: 100_000,
            max_items: 1_000,
            retention_secs: Some(60),
        });
        for _ in 0..count {
            let mut response = StoredResponse::new(None);
            response.safety_identifier = Some("one".to_string());
            store.store_response(response).await.unwrap();
        }
        let before = listed_ids_read();
        assert_eq!(store.evict_at(Utc::now() + TimeDelta::seconds(61)), count);
        let read = listed_ids_read() - before;
        let bound = 2 * count as u64;
        assert!(
            read <= bound,
            "{count} responses of one identifier: {read} listed ids read, above {bound}"
        );
        assert_eq!(store.stats().identifier_count, 0);
    }
}

/// A store of a response under a new id reads no listed id, whatever the
/// count of the responses its safety identifier lists, and each is listed
/// once.
#[tokio::test]
async fn a_store_under_a_new_id_reads_no_listed_id() {
    let store = MemoryResponseStorage::new();
    let before = listed_ids_read();
    for _ in 0..200 {
        let mut response = StoredResponse::new(None);
        response.safety_identifier = Some("one".to_string());
        store.store_response(response).await.unwrap();
    }
    assert_eq!(
        listed_ids_read() - before,
        0,
        "listed ids read by 200 stores under one identifier"
    );
    let listed = store
        .list_identifier_responses("one", None, None)
        .await
        .unwrap();
    assert_eq!(listed.len(), 200);
}

/// A record stored again under its id with another safety identifier leaves
/// the list of the first: the list by the first identifier answers nothing
/// and its delete removes nothing, the record stays listed once under the
/// identifier it carries, and the stores behind it read no listed id.
#[tokio::test]
async fn a_record_stored_again_with_another_identifier_leaves_the_list_of_the_first() {
    let store = MemoryResponseStorage::new();
    let mut first = StoredResponse::new(None);
    first.safety_identifier = Some("first".to_string());
    let id = first.id.clone();
    store.store_response(first).await.unwrap();
    let mut again = StoredResponse::new(None);
    again.id = id.clone();
    again.safety_identifier = Some("second".to_string());
    store.store_response(again).await.unwrap();

    let by_first = store
        .list_identifier_responses("first", None, None)
        .await
        .unwrap();
    assert_eq!(by_first.len(), 0, "responses the first identifier lists");
    assert_eq!(
        store.stats().identifier_count,
        1,
        "the emptied list of the first leaves the index"
    );
    assert_eq!(
        store
            .delete_identifier_responses("first", None)
            .await
            .unwrap(),
        0,
        "responses the delete by the first identifier removed"
    );
    let by_second = store
        .list_identifier_responses("second", None, None)
        .await
        .unwrap();
    assert_eq!(by_second.len(), 1, "responses the second identifier lists");
    assert!(
        by_second.iter().all(|response| response.id == id),
        "the record in the list of the identifier it carries"
    );

    let before = listed_ids_read();
    for _ in 0..50 {
        let mut response = StoredResponse::new(None);
        response.safety_identifier = Some("second".to_string());
        store.store_response(response).await.unwrap();
    }
    assert_eq!(
        listed_ids_read() - before,
        0,
        "listed ids read by 50 stores behind a record that changed its identifier"
    );
}

/// A record stored again under its id with another safety identifier and then
/// deleted leaves no id behind: a new record under that id with the first
/// identifier is listed once, and a record stored again with its own
/// identifier stays listed once.
#[tokio::test]
async fn an_id_that_returns_under_its_first_identifier_is_listed_once() {
    let store = MemoryResponseStorage::new();
    let mut first = StoredResponse::new(None);
    first.safety_identifier = Some("old".to_string());
    let id = first.id.clone();
    store.store_response(first).await.unwrap();
    for identifier in ["old", "new"] {
        let mut again = StoredResponse::new(None);
        again.id = id.clone();
        again.safety_identifier = Some(identifier.to_string());
        store.store_response(again).await.unwrap();
    }
    store.delete_response(&id).await.unwrap();
    let mut back = StoredResponse::new(None);
    back.id = id.clone();
    back.safety_identifier = Some("old".to_string());
    store.store_response(back).await.unwrap();
    let listed = store
        .list_identifier_responses("old", None, None)
        .await
        .unwrap();
    assert_eq!(
        listed.iter().filter(|response| response.id == id).count(),
        1,
        "the returned id in the list of its old identifier"
    );
}

/// A record stored first with no safety identifier and again under its id
/// with one leaves no id in another list: the stores behind it read no listed
/// id, and the record is listed once.
#[tokio::test]
async fn a_first_identifier_of_a_record_leaves_the_later_stores_without_a_walk() {
    let store = MemoryResponseStorage::new();
    let bare = StoredResponse::new(None);
    let id = bare.id.clone();
    store.store_response(bare).await.unwrap();
    let mut named = StoredResponse::new(None);
    named.id = id.clone();
    named.safety_identifier = Some("one".to_string());
    store.store_response(named).await.unwrap();
    let before = listed_ids_read();
    for _ in 0..50 {
        let mut response = StoredResponse::new(None);
        response.safety_identifier = Some("one".to_string());
        store.store_response(response).await.unwrap();
    }
    assert_eq!(
        listed_ids_read() - before,
        0,
        "listed ids read by 50 stores behind a first identifier"
    );
    let listed = store
        .list_identifier_responses("one", None, None)
        .await
        .unwrap();
    assert_eq!(listed.len(), 51);
    assert_eq!(
        listed.iter().filter(|response| response.id == id).count(),
        1,
        "the record that took its first identifier in the list"
    );
}

/// A record stored again under its id with no safety identifier leaves the
/// list of the one it had, which answers nothing then: stored once more with
/// that identifier, the record is listed once.
#[tokio::test]
async fn a_record_stored_again_with_no_identifier_leaves_the_list_of_the_one_it_had() {
    let store = MemoryResponseStorage::new();
    let mut first = StoredResponse::new(None);
    first.safety_identifier = Some("one".to_string());
    let id = first.id.clone();
    store.store_response(first).await.unwrap();
    let mut bare = StoredResponse::new(None);
    bare.id = id.clone();
    store.store_response(bare).await.unwrap();
    let left = store
        .list_identifier_responses("one", None, None)
        .await
        .unwrap();
    assert_eq!(left.len(), 0, "responses the identifier it had lists");
    let mut back = StoredResponse::new(None);
    back.id = id.clone();
    back.safety_identifier = Some("one".to_string());
    store.store_response(back).await.unwrap();
    let listed = store
        .list_identifier_responses("one", None, None)
        .await
        .unwrap();
    assert_eq!(
        listed.iter().filter(|response| response.id == id).count(),
        1,
        "the returned id in the list of the identifier it had"
    );
}

/// A clear takes every list with it, so the stores behind it read no listed
/// id, also where a record was stored again with another safety identifier
/// before the clear.
#[tokio::test]
async fn a_clear_behind_a_moved_record_leaves_the_later_stores_without_a_walk() {
    let store = MemoryResponseStorage::new();
    let mut first = StoredResponse::new(None);
    first.safety_identifier = Some("old".to_string());
    let id = first.id.clone();
    store.store_response(first).await.unwrap();
    let mut again = StoredResponse::new(None);
    again.id = id;
    again.safety_identifier = Some("new".to_string());
    store.store_response(again).await.unwrap();
    store.clear();
    let before = listed_ids_read();
    for _ in 0..50 {
        let mut response = StoredResponse::new(None);
        response.safety_identifier = Some("one".to_string());
        store.store_response(response).await.unwrap();
    }
    assert_eq!(
        listed_ids_read() - before,
        0,
        "listed ids read by 50 stores behind a clear"
    );
    let listed = store
        .list_identifier_responses("one", None, None)
        .await
        .unwrap();
    assert_eq!(listed.len(), 50);
}

/// The sweep of unstored responses drops many of one safety identifier in a
/// pass that reads the list of that identifier once.
#[tokio::test]
async fn the_sweep_of_unstored_responses_reads_the_list_of_an_identifier_once() {
    for count in [256usize, 1_024, 4_096] {
        let store = MemoryResponseStorage::new();
        let cutoff = Utc::now();
        let past = cutoff.timestamp() - 60;
        for _ in 0..count {
            let mut response = StoredResponse::new(None);
            response.safety_identifier = Some("one".to_string());
            response.raw_response =
                json!({"status": "completed", "store": false, "completed_at": past});
            store.store_response(response).await.unwrap();
        }
        let before = listed_ids_read();
        assert_eq!(
            store.delete_unstored_older_than(cutoff).await.unwrap(),
            count
        );
        let read = listed_ids_read() - before;
        assert!(
            read <= count as u64,
            "{count} unstored responses of one identifier: {read} listed ids read"
        );
        assert_eq!(store.stats().response_count, 0);
        assert_eq!(store.stats().identifier_count, 0);
    }
}

/// A pass that drops several responses leaves each safety identifier the ids
/// of its responses that stay, in the order they were stored, and no list for
/// an identifier whose responses all went; so does a pass that drops one.
#[tokio::test]
async fn an_eviction_leaves_each_identifier_the_ids_of_its_responses_that_stay() {
    let store = MemoryResponseStorage::with_config(&MemoryConfig {
        max_responses: 100,
        max_items: 100,
        retention_secs: Some(60),
    });
    let start = Utc::now();
    let stored = |id: &str, identifier: Option<&str>, seconds: i64| {
        let mut response = StoredResponse::new(None);
        response.id = ResponseId::from(id);
        response.safety_identifier = identifier.map(str::to_string);
        let at = start + TimeDelta::seconds(seconds);
        assert!(store.store_response_if_absent_at(response, at).is_ok());
    };
    let listed = |identifier: &str| -> Option<Vec<String>> {
        let inner = store.store.read();
        let ids = inner.identifier_index.get(identifier)?;
        Some(ids.iter().map(|id| id.0.clone()).collect())
    };
    for (id, identifier) in [
        ("a1", Some("a")),
        ("b1", Some("b")),
        ("n1", None),
        ("a2", Some("a")),
        ("c1", Some("c")),
    ] {
        stored(id, identifier, 0);
    }
    // A list above the short bound: its dropped records leave behind the pass.
    for index in 0..SHORT_LIST + 4 {
        stored(&format!("d-old-{index}"), Some("d"), 0);
    }
    stored("a3", Some("a"), 20);
    stored("b2", Some("b"), 40);
    stored("a4", Some("a"), 40);
    stored("d-new-1", Some("d"), 40);
    stored("d-new-2", Some("d"), 40);

    // Several go: all stored first, of four identifiers and of none.
    assert_eq!(
        store.evict_at(start + TimeDelta::seconds(61)),
        5 + SHORT_LIST + 4
    );
    assert_eq!(listed("a"), Some(vec!["a3".to_string(), "a4".to_string()]));
    assert_eq!(listed("b"), Some(vec!["b2".to_string()]));
    assert_eq!(listed("c"), None);
    assert_eq!(
        listed("d"),
        Some(vec!["d-new-1".to_string(), "d-new-2".to_string()])
    );
    assert_eq!(store.stats().identifier_count, 3);

    // One goes.
    assert_eq!(store.evict_at(start + TimeDelta::seconds(81)), 1);
    assert_eq!(listed("a"), Some(vec!["a4".to_string()]));
    assert_eq!(listed("b"), Some(vec!["b2".to_string()]));

    // The last four go, and their lists with them.
    assert_eq!(store.evict_at(start + TimeDelta::seconds(101)), 4);
    assert_eq!(store.stats().identifier_count, 0);
    assert_eq!(store.stats().response_count, 0);
}

/// Behind the first record a pass drops, a list of at most `SHORT_LIST` ids is
/// walked for each of its dropped records and a longer one once.
#[tokio::test]
async fn a_short_list_is_walked_a_record_and_a_longer_one_once() {
    for (ids, expected) in [
        (SHORT_LIST, (2 * SHORT_LIST - 1) as u64),
        (SHORT_LIST + 1, (SHORT_LIST + 1) as u64),
    ] {
        let store = MemoryResponseStorage::with_config(&MemoryConfig {
            max_responses: 100,
            max_items: 100,
            retention_secs: Some(60),
        });
        let start = Utc::now();
        let stored = |identifier: &str, seconds: i64| {
            let mut response = StoredResponse::new(None);
            response.safety_identifier = Some(identifier.to_string());
            let at = start + TimeDelta::seconds(seconds);
            assert!(store.store_response_if_absent_at(response, at).is_ok());
        };
        // The first record of the pass is of another identifier; two of the
        // list go with it and the rest of the list stays.
        stored("other", 0);
        stored("listed", 0);
        stored("listed", 0);
        for _ in 2..ids {
            stored("listed", 40);
        }
        let before = listed_ids_read();
        assert_eq!(store.evict_at(start + TimeDelta::seconds(61)), 3);
        assert_eq!(
            listed_ids_read() - before,
            1 + expected,
            "a list of {ids} ids"
        );
    }
}

/// A lookup copies its record behind the lock: the lock covers the lookup and
/// one reference count, so a store does not wait for the copy of a record.
#[tokio::test]
async fn a_lookup_copies_its_record_behind_the_lock() {
    let store = MemoryResponseStorage::new();
    let response = StoredResponse::new(None);
    let id = response.id.clone();
    store.store_response(response).await.unwrap();

    LOCK_FREE_AT_COPY.with(|free| free.set(None));
    let found = store.get_response(&id).await.unwrap();
    assert!(found.is_some(), "the record is answered");
    assert_eq!(
        LOCK_FREE_AT_COPY.with(std::cell::Cell::get),
        Some(true),
        "the write lock is free while the record is copied"
    );
}

/// An item read copies its items behind the lock: the lock covers the walk and
/// one reference count an item, so a write does not wait for the copies.
#[tokio::test]
async fn an_item_read_copies_its_items_behind_the_lock() {
    let store = MemoryConversationItemStorage::new();
    let conversation = ConversationId::from("conv_copy_behind_the_lock");
    let created = store
        .create_item(make_item(
            "message",
            Some("user"),
            json!([{"type": "input_text", "text": "hello"}]),
        ))
        .await
        .unwrap();
    store
        .link_item(&conversation, &created.id, Utc::now())
        .await
        .unwrap();

    LOCK_FREE_AT_COPY.with(|free| free.set(None));
    let listed = store
        .list_items(
            &conversation,
            ListParams {
                limit: 10,
                order: SortOrder::Asc,
                after: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(listed.len(), 1, "the list answers the linked item");
    assert!(
        listed[0].id == created.id && listed[0].content == created.content,
        "the listed item is the stored one"
    );
    assert_eq!(
        LOCK_FREE_AT_COPY.with(std::cell::Cell::get),
        Some(true),
        "the write lock is free while a listed item is copied"
    );

    LOCK_FREE_AT_COPY.with(|free| free.set(None));
    let found = store.get_item(&created.id).await.unwrap();
    assert!(
        found.is_some_and(|item| item.content == created.content),
        "the item is answered"
    );
    assert_eq!(
        LOCK_FREE_AT_COPY.with(std::cell::Cell::get),
        Some(true),
        "the write lock is free while a read item is copied"
    );
}

/// A create copies the item it answers behind the lock, for a new id and for
/// an id the store already holds.
#[tokio::test]
async fn a_create_copies_its_answer_behind_the_lock() {
    let store = MemoryConversationItemStorage::new();
    let new_item = |text: &str| NewConversationItem {
        id: Some(ConversationItemId::from("msg_copy_behind_the_lock")),
        ..make_item(
            "message",
            Some("user"),
            json!([{"type": "input_text", "text": text}]),
        )
    };

    // The second create comes with other content under the same id: the
    // store answers the item it holds, so both passes read the first content.
    for (held, text) in [(false, "first"), (true, "second")] {
        LOCK_FREE_AT_COPY.with(|free| free.set(None));
        let created = store.create_item(new_item(text)).await.unwrap();
        assert_eq!(
            created.content,
            new_item("first").content,
            "the stored item is answered (held: {held})"
        );
        assert_eq!(
            LOCK_FREE_AT_COPY.with(std::cell::Cell::get),
            Some(true),
            "the write lock is free while the answer is copied (held: {held})"
        );
    }
    assert_eq!(
        store.stored_record_count(),
        Some(1),
        "one item under the id"
    );
}

/// A record under `id` of `tenant`, open (`in_progress`), with `marker` as
/// its object's text.
fn tenant_record(id: &str, tenant: Option<&str>, marker: &str) -> StoredResponse {
    let mut record = StoredResponse::new(None);
    record.id = ResponseId::from(id);
    record.tenant = tenant.map(str::to_string);
    record.raw_response = json!({"status": "in_progress", "text": marker});
    record
}

#[tokio::test]
async fn a_write_does_not_replace_a_record_of_another_tenant_under_its_id() {
    let store = MemoryResponseStorage::new();
    let id = ResponseId::from("resp_shared");
    store
        .store_response(tenant_record("resp_shared", Some("a"), "first"))
        .await
        .expect("the first record");

    // Another tenant, and a write with no tenant, are refused by both writes
    // with the storage error; the record of the tenant that holds the id
    // stays as it was.
    for writer in [Some("b"), None] {
        let refused = store
            .store_response(tenant_record("resp_shared", writer, "second"))
            .await;
        assert!(
            matches!(refused, Err(ResponseStorageError::StorageError(_))),
            "{writer:?}: {refused:?}"
        );
        let refused = store
            .store_response_if_open(tenant_record("resp_shared", writer, "second"))
            .await;
        assert!(
            matches!(refused, Err(ResponseStorageError::StorageError(_))),
            "{writer:?}: {refused:?}"
        );
    }
    let kept = store.get_response(&id).await.unwrap().expect("kept");
    assert_eq!(kept.tenant.as_deref(), Some("a"));
    assert_eq!(kept.raw_response["text"], "first");

    // The tenant that holds the id replaces it, as before.
    store
        .store_response(tenant_record("resp_shared", Some("a"), "again"))
        .await
        .expect("the same tenant replaces");
    assert!(matches!(
        store
            .store_response_if_open(tenant_record("resp_shared", Some("a"), "open"))
            .await,
        Ok(ConditionalStore::Stored)
    ));
    let kept = store.get_response(&id).await.unwrap().expect("kept");
    assert_eq!(kept.raw_response["text"], "open");

    // An untenanted deployment replaces its records as before.
    let untenanted = ResponseId::from("resp_plain");
    for marker in ["first", "second"] {
        store
            .store_response(tenant_record("resp_plain", None, marker))
            .await
            .expect("no tenant replaces no tenant");
    }
    let plain = store
        .get_response(&untenanted)
        .await
        .unwrap()
        .expect("kept");
    assert_eq!(plain.raw_response["text"], "second");
}

/// A record of another tenant past the retention does not refuse a write
/// under its id: the bounds drop it before the check looks again.
#[tokio::test]
async fn an_expired_record_of_another_tenant_does_not_refuse_a_write() {
    let store = MemoryResponseStorage::with_config(&MemoryConfig {
        retention_secs: Some(60),
        ..MemoryConfig::default()
    });
    let aged = tenant_record("resp_aged", Some("a"), "old");
    let written = Utc::now() - TimeDelta::seconds(61);
    assert!(store.store_response_if_absent_at(aged, written).is_ok());

    store
        .store_response(tenant_record("resp_aged", Some("b"), "new"))
        .await
        .expect("the record past the retention refuses nothing");
    let kept = store
        .get_response(&ResponseId::from("resp_aged"))
        .await
        .unwrap()
        .expect("the new record");
    assert_eq!(kept.tenant.as_deref(), Some("b"));
    assert_eq!(kept.raw_response["text"], "new");
    assert_eq!(store.stats().response_count, 1);
}

/// A write of the same tenant over its record past the retention replaces
/// it in its place in the order, as any replaced record, so the pass of that
/// write drops it.
#[tokio::test]
async fn a_write_over_an_expired_record_of_its_tenant_keeps_its_place() {
    let store = MemoryResponseStorage::with_config(&MemoryConfig {
        retention_secs: Some(60),
        ..MemoryConfig::default()
    });
    let aged = tenant_record("resp_aged", Some("a"), "old");
    let written = Utc::now() - TimeDelta::seconds(61);
    assert!(store.store_response_if_absent_at(aged, written).is_ok());

    store
        .store_response(tenant_record("resp_aged", Some("a"), "new"))
        .await
        .expect("the same tenant replaces");
    assert!(
        store
            .get_response(&ResponseId::from("resp_aged"))
            .await
            .unwrap()
            .is_none(),
        "the replaced record kept the place of the old one"
    );
    assert_eq!(store.stats().response_count, 0);
}

/// A running record the count bound passed over is queued again behind a
/// newer entry, where the pass of a write ends before it: its own stamp
/// decides whether it refuses a write of another tenant under its id.
#[tokio::test]
async fn a_record_queued_again_is_judged_by_its_own_stamp() {
    for (age, stored) in [(61, true), (40, false)] {
        let store = MemoryResponseStorage::with_config(&MemoryConfig {
            max_responses: 2,
            retention_secs: Some(60),
            ..MemoryConfig::default()
        });
        let base = Utc::now();
        let at = |seconds: i64| base - TimeDelta::seconds(age - seconds);
        let held = tenant_record("resp_held", Some("a"), "old");
        assert!(store.store_response_if_absent_at(held, at(0)).is_ok());
        // Two finished records over the bound: the running one is queued
        // again behind them and the older finished one goes.
        for (seconds, id) in [(30, "resp_done_1"), (31, "resp_done_2")] {
            let mut done = tenant_record(id, Some("a"), "done");
            done.raw_response["status"] = json!("completed");
            assert!(store.store_response_if_absent_at(done, at(seconds)).is_ok());
        }
        assert_eq!(store.stats().response_count, 2);

        let written = store
            .store_response(tenant_record("resp_held", Some("b"), "new"))
            .await;
        let kept = store
            .get_response(&ResponseId::from("resp_held"))
            .await
            .unwrap()
            .expect("a record under the id");
        if stored {
            assert!(written.is_ok(), "{age}: {written:?}");
            assert_eq!(kept.tenant.as_deref(), Some("b"));
            assert_eq!(kept.raw_response["text"], "new");
        } else {
            assert!(
                matches!(written, Err(ResponseStorageError::StorageError(_))),
                "{age}: {written:?}"
            );
            assert_eq!(kept.tenant.as_deref(), Some("a"));
            assert_eq!(kept.raw_response["text"], "old");
        }
        assert_eq!(store.stats().response_count, 2);
    }
}

/// A conditional write that meets a closed record copies it behind the lock,
/// as a lookup does: the lock covers the check and one reference count, so a
/// store or a lookup does not wait for the copy of a large record.
#[tokio::test]
async fn a_conditional_write_copies_a_closed_record_behind_the_lock() {
    let store = MemoryResponseStorage::new();
    let mut response = StoredResponse::new(None);
    response.id = ResponseId::from("resp_closed");
    response.input = json!([{"type": "message", "role": "user", "content": "hello"}]);
    response.raw_response = json!({"id": "resp_closed", "status": "completed"});
    store.store_response(response.clone()).await.unwrap();

    LOCK_FREE_AT_COPY.with(|free| free.set(None));
    let ConditionalStore::Closed(current) = store
        .store_response_if_open(response.clone())
        .await
        .unwrap()
    else {
        panic!("a completed record is closed");
    };
    assert_eq!(current.input, response.input, "the input is handed back");
    assert_eq!(current.raw_response, response.raw_response);
    assert_eq!(
        LOCK_FREE_AT_COPY.with(std::cell::Cell::get),
        Some(true),
        "the write lock is free while a store copies the closed record"
    );

    LOCK_FREE_AT_COPY.with(|free| free.set(None));
    let ConditionalStore::Closed(current) = store
        .update_response_object_if_open(&response.id, json!({"status": "in_progress"}))
        .await
        .unwrap()
    else {
        panic!("a completed record is closed");
    };
    assert_eq!(current.input, response.input, "the input is handed back");
    assert_eq!(current.raw_response, response.raw_response);
    assert_eq!(
        LOCK_FREE_AT_COPY.with(std::cell::Cell::get),
        Some(true),
        "the write lock is free while an update copies the closed record"
    );
}
