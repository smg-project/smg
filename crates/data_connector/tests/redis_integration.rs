//! Opt-in (`#[ignore]`) like the Postgres ones, since they need a real server. Run:
//! `DATA_CONNECTOR_TEST_REDIS_URL=redis://127.0.0.1:6379/0 cargo test -p data-connector --test
//! redis_integration -- --ignored`.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use data_connector::{
    create_storage, AddedAtSequence, ConditionalStore, ConversationItemId, HistoryBackend,
    ListParams, NewConversation, NewConversationItem, RedisConfig, ResponseId, ResponseStorage,
    SchemaConfig, SortOrder, StorageBundle, StorageFactoryConfig, StoredResponse,
};
use redis::aio::MultiplexedConnection;
use serde_json::json;

mod common;
use common::Relay;

fn test_redis_url() -> Option<String> {
    std::env::var("DATA_CONNECTOR_TEST_REDIS_URL").ok()
}

/// The retention the bundles below are built with: one day, in the days the
/// configuration takes and in the milliseconds `PTTL` answers.
const RETENTION_DAYS: u64 = 1;
const RETENTION_MS: i64 = 86_400_000;

async fn redis_bundle(url: &str) -> Result<StorageBundle, String> {
    let redis_cfg = RedisConfig {
        url: url.to_string(),
        pool_max: 4,
        op_timeout_secs: RedisConfig::default_op_timeout_secs(),
        schema: None,
        retention_days: Some(RETENTION_DAYS),
    };
    create_storage(StorageFactoryConfig {
        backend: &HistoryBackend::Redis,
        oracle: None,
        postgres: None,
        redis: Some(&redis_cfg),
        memory: None,
        hook: None,
    })
    .await
}

fn response_with_output_items() -> (StoredResponse, String, String) {
    let mut stored = StoredResponse::new(None);
    let msg_id = format!("msg_{}", stored.id.0);
    let rs_id = format!("rs_{}", stored.id.0);
    stored.input = json!([{"type": "message", "role": "user", "content": "hi"}]);
    stored.raw_response = json!({
        "id": stored.id.0,
        "output": [
            {"type": "reasoning", "id": rs_id, "summary": []},
            {"type": "message", "id": msg_id, "role": "assistant", "status": "completed",
             "content": [{"type": "output_text", "text": "hello", "annotations": []}]}
        ]
    });
    (stored, msg_id, rs_id)
}

#[tokio::test]
#[ignore = "requires a live Redis server; set DATA_CONNECTOR_TEST_REDIS_URL and run with -- --ignored"]
async fn find_response_by_output_item_follows_the_keys_written_at_store_time() {
    let Some(url) = test_redis_url() else {
        return;
    };
    let resp = redis_bundle(&url)
        .await
        .expect("failed to initialize Redis storage")
        .response_storage;

    let (stored, msg_id, rs_id) = response_with_output_items();
    let response_id = resp.store_response(stored).await.expect("store response");

    for item_id in [&msg_id, &rs_id] {
        let found = resp
            .find_response_by_output_item(item_id)
            .await
            .expect("lookup by output item id");
        assert_eq!(found.map(|r| r.id), Some(response_id.clone()), "{item_id}");
    }
    let unknown = resp
        .find_response_by_output_item(&format!("msg_unknown_{}", response_id.0))
        .await
        .expect("lookup of an unknown id");
    assert!(unknown.is_none());

    resp.delete_response(&response_id)
        .await
        .expect("delete response");
    let gone = resp
        .find_response_by_output_item(&msg_id)
        .await
        .expect("lookup after delete");
    assert!(gone.is_none());
}

#[tokio::test]
#[ignore = "requires a live Redis server; set DATA_CONNECTOR_TEST_REDIS_URL and run with -- --ignored"]
async fn deleting_the_responses_of_an_identifier_drops_their_output_item_keys() {
    let Some(url) = test_redis_url() else {
        return;
    };
    let resp = redis_bundle(&url)
        .await
        .expect("failed to initialize Redis storage")
        .response_storage;

    let (mut stored, msg_id, _) = response_with_output_items();
    let identifier = format!("sid_{}", stored.id.0);
    stored.safety_identifier = Some(identifier.clone());
    resp.store_response(stored).await.expect("store response");
    assert!(resp
        .find_response_by_output_item(&msg_id)
        .await
        .expect("lookup by output item id")
        .is_some());

    let deleted = resp
        .delete_identifier_responses(&identifier, None)
        .await
        .expect("delete the identifier's responses");
    assert_eq!(deleted, 1);
    let gone = resp
        .find_response_by_output_item(&msg_id)
        .await
        .expect("lookup after delete");
    assert!(gone.is_none());
}

#[tokio::test]
#[ignore = "requires a live Redis server; set DATA_CONNECTOR_TEST_REDIS_URL and run with -- --ignored"]
async fn a_conversation_longer_than_the_listing_lists_its_newest_items_under_desc_and_its_oldest_under_asc(
) {
    let Some(url) = test_redis_url() else {
        return;
    };
    let bundle = redis_bundle(&url)
        .await
        .expect("failed to initialize Redis storage");
    let conversation = bundle
        .conversation_storage
        .create_conversation(NewConversation {
            id: None,
            metadata: None,
            tenant: None,
        })
        .await
        .expect("create conversation");
    let items = bundle.conversation_item_storage;

    let nonce = &conversation.id.0;
    let mut stamps = AddedAtSequence::new();
    let mut ids = Vec::new();
    for n in 1..=150 {
        let id = ConversationItemId::from(format!("msg_{n}_{nonce}").as_str());
        items
            .create_item(NewConversationItem {
                id: Some(id.clone()),
                response_id: None,
                item_type: "message".to_string(),
                role: Some("user".to_string()),
                content: json!([]),
                status: Some("completed".to_string()),
                tenant: None,
            })
            .await
            .expect("create item");
        items
            .link_item(&conversation.id, &id, stamps.next_added_at())
            .await
            .expect("link item");
        ids.push(id);
    }

    let list = |order: SortOrder| {
        let items = items.clone();
        let conversation_id = conversation.id.clone();
        let params = ListParams {
            limit: 101,
            order,
            after: None,
        };
        async move {
            items
                .list_items(&conversation_id, params)
                .await
                .expect("list items")
                .into_iter()
                .map(|item| item.id)
                .collect::<Vec<_>>()
        }
    };

    let newest_first: Vec<ConversationItemId> = ids[49..].iter().rev().cloned().collect();
    assert_eq!(list(SortOrder::Desc).await, newest_first);
    assert_eq!(list(SortOrder::Asc).await, ids[..101].to_vec());
}

#[tokio::test]
#[ignore = "requires a live Redis server; set DATA_CONNECTOR_TEST_REDIS_URL and run with -- --ignored"]
async fn a_page_behind_a_cursor_late_among_items_of_one_stamp_lists_the_items_behind_it() {
    let Some(url) = test_redis_url() else {
        return;
    };
    let bundle = redis_bundle(&url)
        .await
        .expect("failed to initialize Redis storage");
    let conversation = bundle
        .conversation_storage
        .create_conversation(NewConversation {
            id: None,
            metadata: None,
            tenant: None,
        })
        .await
        .expect("create conversation");
    let items = bundle.conversation_item_storage;

    let nonce = &conversation.id.0;
    let mut stamps = AddedAtSequence::new();
    let mut links = vec![
        ("a1".to_string(), stamps.next_added_at()),
        ("a2".to_string(), stamps.next_added_at()),
    ];
    let one_stamp = stamps.next_added_at();
    links.extend((0..40).map(|n| (format!("t{n:02}"), one_stamp)));
    links.push(("z1".to_string(), stamps.next_added_at()));
    links.push(("z2".to_string(), stamps.next_added_at()));
    let mut ids = Vec::new();
    for (name, added_at) in links {
        let id = ConversationItemId::from(format!("msg_{name}_{nonce}").as_str());
        items
            .create_item(NewConversationItem {
                id: Some(id.clone()),
                response_id: None,
                item_type: "message".to_string(),
                role: Some("user".to_string()),
                content: json!([]),
                status: Some("completed".to_string()),
                tenant: None,
            })
            .await
            .expect("create item");
        items
            .link_item(&conversation.id, &id, added_at)
            .await
            .expect("link item");
        ids.push(id);
    }

    let page = |order: SortOrder, after: &ConversationItemId, limit: usize| {
        let items = items.clone();
        let conversation_id = conversation.id.clone();
        let params = ListParams {
            limit,
            order,
            after: Some(after.0.clone()),
        };
        async move {
            let (page, ended) = items
                .list_page(&conversation_id, params)
                .await
                .expect("list page");
            let ids: Vec<ConversationItemId> = page.into_iter().map(|item| item.id).collect();
            (ids, ended)
        }
    };

    let (first_of_40, last_of_40) = (&ids[2], &ids[41]);
    assert_eq!(
        page(SortOrder::Asc, last_of_40, 1).await,
        (ids[42..43].to_vec(), false)
    );
    assert_eq!(
        page(SortOrder::Asc, last_of_40, 2).await,
        (ids[42..].to_vec(), true)
    );
    assert_eq!(
        page(SortOrder::Desc, first_of_40, 1).await,
        (ids[1..2].to_vec(), false)
    );
    assert_eq!(
        page(SortOrder::Desc, first_of_40, 2).await,
        (vec![ids[1].clone(), ids[0].clone()], true)
    );
}

#[tokio::test]
#[ignore = "requires a live Redis server; set DATA_CONNECTOR_TEST_REDIS_URL and run with -- --ignored"]
async fn a_walk_by_pages_through_items_of_one_stamp_lists_every_item_once() {
    let Some(url) = test_redis_url() else {
        return;
    };
    let bundle = redis_bundle(&url)
        .await
        .expect("failed to initialize Redis storage");
    let conversation = bundle
        .conversation_storage
        .create_conversation(NewConversation {
            id: None,
            metadata: None,
            tenant: None,
        })
        .await
        .expect("create conversation");
    let items = bundle.conversation_item_storage;

    let nonce = &conversation.id.0;
    let mut stamps = AddedAtSequence::new();
    let mut links = vec![
        ("a1".to_string(), stamps.next_added_at()),
        ("a2".to_string(), stamps.next_added_at()),
    ];
    let one_stamp = stamps.next_added_at();
    links.extend((0..40).map(|n| (format!("t{n:02}"), one_stamp)));
    links.push(("z1".to_string(), stamps.next_added_at()));
    links.push(("z2".to_string(), stamps.next_added_at()));
    let mut ids = Vec::new();
    for (name, added_at) in links {
        let id = ConversationItemId::from(format!("msg_{name}_{nonce}").as_str());
        items
            .create_item(NewConversationItem {
                id: Some(id.clone()),
                response_id: None,
                item_type: "message".to_string(),
                role: Some("user".to_string()),
                content: json!([]),
                status: Some("completed".to_string()),
                tenant: None,
            })
            .await
            .expect("create item");
        items
            .link_item(&conversation.id, &id, added_at)
            .await
            .expect("link item");
        ids.push(id);
    }

    for order in [SortOrder::Asc, SortOrder::Desc] {
        let mut in_order = ids.clone();
        if order == SortOrder::Desc {
            in_order.reverse();
        }
        for begun_behind in 0..3_usize {
            let mut after = begun_behind
                .checked_sub(1)
                .map(|last| in_order[last].0.clone());
            let mut listed = Vec::new();
            loop {
                let params = ListParams {
                    limit: 3,
                    order,
                    after: after.take(),
                };
                let (page, ended) = items
                    .list_page(&conversation.id, params)
                    .await
                    .expect("list page");
                let full = page.len() == 3;
                after = page.last().map(|item| item.id.0.clone());
                listed.extend(page.into_iter().map(|item| item.id));
                if ended || !full {
                    break;
                }
            }
            assert_eq!(
                listed,
                in_order[begun_behind..],
                "{order:?}, begun behind {begun_behind} items"
            );
        }
    }
}

#[tokio::test]
#[ignore = "requires a live Redis server; set DATA_CONNECTOR_TEST_REDIS_URL and run with -- --ignored"]
async fn deleting_a_conversation_answers_once_whether_it_existed() {
    let Some(url) = test_redis_url() else {
        return;
    };
    let bundle = redis_bundle(&url)
        .await
        .expect("failed to initialize Redis storage");
    let conversations = bundle.conversation_storage;
    let created = conversations
        .create_conversation(NewConversation::default())
        .await
        .expect("create conversation");

    let deleted = conversations
        .delete_conversation(&created.id)
        .await
        .expect("delete an existing conversation");
    assert!(deleted, "the conversation existed");
    let again = conversations
        .delete_conversation(&created.id)
        .await
        .expect("delete a conversation that is gone");
    assert!(!again, "a second delete finds nothing");
    assert!(conversations
        .get_conversation(&created.id)
        .await
        .expect("lookup after delete")
        .is_none());
}

#[tokio::test]
#[ignore = "requires a live Redis server; set DATA_CONNECTOR_TEST_REDIS_URL and run with -- --ignored"]
async fn a_store_that_stops_answering_fails_the_call_at_its_bound() {
    let Some(url) = test_redis_url() else {
        return;
    };
    let (relay, relayed_url) = Relay::in_front_of(&url, 6379).expect("start the relay");
    let redis_cfg: RedisConfig = serde_json::from_value(json!({
        "url": relayed_url,
        "pool_max": 4,
        "op_timeout_secs": 1,
        "retention_days": 1,
    }))
    .expect("a Redis config with a call bound");
    let resp = create_storage(StorageFactoryConfig {
        backend: &HistoryBackend::Redis,
        oracle: None,
        postgres: None,
        redis: Some(&redis_cfg),
        memory: None,
        hook: None,
    })
    .await
    .expect("failed to initialize Redis storage")
    .response_storage;
    let mut stored = StoredResponse::new(None);
    stored.raw_response = json!({"id": stored.id.0, "status": "completed"});
    let id = resp.store_response(stored).await.expect("store response");

    relay.hold();
    let started = Instant::now();
    let outcome = tokio::time::timeout(Duration::from_secs(10), resp.get_response(&id)).await;
    let elapsed = started.elapsed();
    relay.release();
    let result = outcome.unwrap_or_else(|_| {
        panic!("the read was still waiting on the store after 10 s: nothing bounds a store call")
    });
    let err = result.expect_err("a store that does not answer must fail the call");
    assert!(
        elapsed >= Duration::from_secs(1) && elapsed < Duration::from_secs(5),
        "the call failed after {elapsed:?}; the bound is 1 s"
    );
    let message = err.to_string();
    assert!(
        message.contains("redis get_response") && message.contains("bound of 1 s"),
        "{message}"
    );

    let read_back = tokio::time::timeout(Duration::from_secs(10), resp.get_response(&id))
        .await
        .expect("the read after the release must return")
        .expect("the read after the release must succeed");
    assert_eq!(read_back.map(|r| r.id), Some(id));
}

#[tokio::test]
#[ignore = "requires a live Redis server; set DATA_CONNECTOR_TEST_REDIS_URL and run with -- --ignored"]
async fn a_store_a_few_hundred_milliseconds_away_still_answers() {
    let Some(url) = test_redis_url() else {
        return;
    };
    let (relay, relayed_url) = Relay::in_front_of(&url, 6379).expect("start the relay");
    // 400 ms on each direction: about 0.8 s per round trip, connecting included.
    relay.delay(Duration::from_millis(400));
    let redis_cfg: RedisConfig = serde_json::from_value(json!({
        "url": relayed_url,
        "pool_max": 4,
        "retention_days": 1,
    }))
    .expect("a Redis config with the default call bound");
    let resp = create_storage(StorageFactoryConfig {
        backend: &HistoryBackend::Redis,
        oracle: None,
        postgres: None,
        redis: Some(&redis_cfg),
        memory: None,
        hook: None,
    })
    .await
    .expect("failed to initialize Redis storage")
    .response_storage;
    let mut stored = StoredResponse::new(None);
    stored.raw_response = json!({"id": stored.id.0, "status": "completed"});
    let started = Instant::now();
    let id = resp
        .store_response(stored)
        .await
        .expect("a store a few hundred milliseconds away must take the write");
    let read_back = resp
        .get_response(&id)
        .await
        .expect("a store a few hundred milliseconds away must answer the read");
    assert_eq!(read_back.map(|r| r.id), Some(id));
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "two calls took {:?}",
        started.elapsed()
    );
}

#[tokio::test]
#[ignore = "requires a live Redis server; set DATA_CONNECTOR_TEST_REDIS_URL and run with -- --ignored"]
async fn a_conditional_store_without_an_object_column_writes_while_the_record_exists() {
    let Some(url) = test_redis_url() else {
        return;
    };
    let mut schema = SchemaConfig::default();
    schema
        .responses
        .skip_columns
        .insert("raw_response".to_string());
    let redis_cfg = RedisConfig {
        url: url.clone(),
        pool_max: 4,
        op_timeout_secs: RedisConfig::default_op_timeout_secs(),
        schema: Some(schema),
        retention_days: Some(1),
    };
    let resp = create_storage(StorageFactoryConfig {
        backend: &HistoryBackend::Redis,
        oracle: None,
        postgres: None,
        redis: Some(&redis_cfg),
        memory: None,
        hook: None,
    })
    .await
    .expect("failed to initialize Redis storage")
    .response_storage;

    let mut queued = StoredResponse::new(None);
    queued.model = Some("m".to_string());
    queued.raw_response = json!({"id": queued.id.0, "status": "queued"});
    let id = resp
        .store_response(queued.clone())
        .await
        .expect("store response");
    let mut result = queued.clone();
    result.model = Some("m2".to_string());
    result.raw_response = json!({"id": id.0, "status": "completed"});
    assert!(
        matches!(
            resp.store_response_if_open(result)
                .await
                .expect("conditional store"),
            ConditionalStore::Stored
        ),
        "the record exists: the write lands"
    );
    let read = resp
        .get_response(&id)
        .await
        .expect("read")
        .expect("the record");
    assert_eq!(read.model.as_deref(), Some("m2"), "the write landed");
    assert!(read.raw_response.is_null(), "no object column");
    assert!(matches!(
        resp.store_response_if_open(queued.clone())
            .await
            .expect("conditional store"),
        ConditionalStore::Stored
    ));
    assert!(matches!(
        resp.update_response_object_if_open(&id, json!({"id": id.0, "status": "cancelled"}))
            .await
            .expect("conditional update"),
        ConditionalStore::Stored
    ));
    let mut unknown = queued.clone();
    unknown.id = ResponseId::new();
    assert!(
        matches!(
            resp.store_response_if_open(unknown)
                .await
                .expect("conditional store"),
            ConditionalStore::Missing
        ),
        "a record that is gone takes nothing"
    );
    resp.delete_response(&id).await.expect("delete response");

    let resp = redis_bundle(&url)
        .await
        .expect("failed to initialize Redis storage")
        .response_storage;
    let mut queued = StoredResponse::new(None);
    queued.raw_response = json!({"id": queued.id.0, "status": "queued"});
    let id = resp
        .store_response(queued.clone())
        .await
        .expect("store response");
    let client = redis::Client::open(url.as_str()).expect("a client for the test's own commands");
    let mut conn = client
        .get_multiplexed_async_connection()
        .await
        .expect("connect");
    let removed: i64 = redis::cmd("HDEL")
        .arg(format!("response:{}", id.0))
        .arg("raw_response")
        .query_async(&mut conn)
        .await
        .expect("drop the object field");
    assert_eq!(removed, 1);
    let mut completed = queued.clone();
    completed.raw_response = json!({"id": id.0, "status": "completed"});
    assert!(
        matches!(
            resp.store_response_if_open(completed)
                .await
                .expect("conditional store"),
            ConditionalStore::Stored
        ),
        "a hash without the object field is open"
    );
    let read = resp
        .get_response(&id)
        .await
        .expect("read")
        .expect("the record");
    assert_eq!(read.raw_response["status"], "completed");
    resp.delete_response(&id).await.expect("delete response");
}

struct OpenRecord {
    relay: Relay,
    storage: Arc<dyn ResponseStorage>,
    server: MultiplexedConnection,
    result: StoredResponse,
    msg_id: String,
    rs_id: String,
    hash_key: String,
}

#[expect(
    clippy::expect_used,
    reason = "the helpers of the tests below: a failure in one fails the test"
)]
impl OpenRecord {
    async fn through_a_relay(url: &str) -> Self {
        let (relay, relayed_url) = Relay::in_front_of(url, 6379).expect("start the relay");
        let storage = redis_bundle(&relayed_url)
            .await
            .expect("failed to initialize Redis storage")
            .response_storage;
        let mut server = redis::Client::open(url)
            .expect("a client for the test's own commands")
            .get_multiplexed_async_connection()
            .await
            .expect("connect");

        let (mut result, msg_id, rs_id) = response_with_output_items();
        result.raw_response["status"] = json!("completed");
        let id = result.id.clone();
        let mut queued = result.clone();
        queued.raw_response = json!({"id": id.0, "status": "queued", "output": []});
        storage
            .store_response(queued)
            .await
            .expect("store the queued record");
        assert!(matches!(
            storage
                .update_response_object_if_open(
                    &id,
                    json!({"id": id.0, "status": "in_progress", "output": []})
                )
                .await
                .expect("the first transition"),
            ConditionalStore::Stored
        ));
        let hash_key = format!("response:{}", id.0);
        let _: () = redis::cmd("EXPIRE")
            .arg(&hash_key)
            .arg(600)
            .query_async(&mut server)
            .await
            .expect("shorten the record's retention");
        Self {
            relay,
            storage,
            server,
            result,
            msg_id,
            rs_id,
            hash_key,
        }
    }

    async fn ttl(&mut self, key: &str) -> i64 {
        redis::cmd("TTL")
            .arg(key)
            .query_async(&mut self.server)
            .await
            .expect("TTL")
    }

    async fn found_by(&self, item_id: &str) -> Option<ResponseId> {
        self.storage
            .find_response_by_output_item(item_id)
            .await
            .expect("lookup by output item id")
            .map(|response| response.id)
    }

    async fn assert_holds(&mut self, status: &str) {
        let current = self
            .storage
            .get_response(&self.result.id)
            .await
            .expect("read")
            .expect("the record");
        assert_eq!(current.raw_response["status"], status);
        for item_id in [self.msg_id.clone(), self.rs_id.clone()] {
            assert_eq!(
                self.found_by(&item_id).await.as_ref(),
                Some(&self.result.id),
                "{item_id}: the record holds the object, so the item's key finds it"
            );
            let left = self.ttl(&format!("output_item:{item_id}")).await;
            assert!(
                left > 0 && left <= 86_400,
                "{item_id}: the key carries the retention ({left} s left)"
            );
        }
        let left = self.ttl(&self.hash_key.clone()).await;
        assert!(
            left > 600,
            "the write refreshes the record's retention ({left} s left)"
        );
    }
}

#[tokio::test]
#[ignore = "requires a live Redis server; set DATA_CONNECTOR_TEST_REDIS_URL and run with -- --ignored"]
async fn a_conditional_store_whose_answer_is_lost_has_written_its_output_item_keys() {
    let Some(url) = test_redis_url() else {
        return;
    };
    let mut record = OpenRecord::through_a_relay(&url).await;

    record.relay.cut_after("EVALSHA");
    let lost = record
        .storage
        .store_response_if_open(record.result.clone())
        .await;
    assert!(
        lost.is_err(),
        "the answer went with the connection, so the call fails: {lost:?}"
    );
    record.assert_holds("completed").await;

    let ConditionalStore::Closed(current) = record
        .storage
        .store_response_if_open(record.result.clone())
        .await
        .expect("the retry")
    else {
        panic!("the retry finds the record closed");
    };
    assert_eq!(current.raw_response["status"], "completed");
    record.assert_holds("completed").await;

    record
        .storage
        .delete_response(&record.result.id)
        .await
        .expect("delete response");
    assert!(record.found_by(&record.msg_id).await.is_none());
}

#[tokio::test]
#[ignore = "requires a live Redis server; set DATA_CONNECTOR_TEST_REDIS_URL and run with -- --ignored"]
async fn a_conditional_object_update_whose_answer_is_lost_has_written_its_output_item_keys() {
    let Some(url) = test_redis_url() else {
        return;
    };
    let mut record = OpenRecord::through_a_relay(&url).await;
    let mut cancelled = record.result.raw_response.clone();
    cancelled["status"] = json!("cancelled");

    record.relay.cut_after("EVALSHA");
    let lost = record
        .storage
        .update_response_object_if_open(&record.result.id, cancelled.clone())
        .await;
    assert!(
        lost.is_err(),
        "the answer went with the connection, so the call fails: {lost:?}"
    );
    record.assert_holds("cancelled").await;

    let ConditionalStore::Closed(current) = record
        .storage
        .update_response_object_if_open(&record.result.id, cancelled)
        .await
        .expect("the retry")
    else {
        panic!("the retry finds the record closed");
    };
    assert_eq!(current.raw_response["status"], "cancelled");
    record.assert_holds("cancelled").await;

    record
        .storage
        .delete_response(&record.result.id)
        .await
        .expect("delete response");
    assert!(record.found_by(&record.msg_id).await.is_none());
}

#[tokio::test]
#[ignore = "requires a live Redis server; set DATA_CONNECTOR_TEST_REDIS_URL and run with -- --ignored"]
async fn a_closing_write_of_an_unstored_record_whose_answer_is_lost_has_set_its_window() {
    let Some(url) = test_redis_url() else {
        return;
    };
    let (relay, relayed_url) = Relay::in_front_of(&url, 6379).expect("start the relay");
    let mut server = redis::Client::open(url)
        .expect("a client for the test's own commands")
        .get_multiplexed_async_connection()
        .await
        .expect("connect");
    let full = RETENTION_MS - 10_000..=RETENTION_MS;
    for (retention_days, retained, denied) in [
        (Some(RETENTION_DAYS), full, vec![]),
        (None, -1..=-1, vec![]),
        (None, -1..=-1, vec!["-expire", "-setex"]),
    ] {
        // The first run of a script loads it; the answer cut below has to be that of the write.
        let first = restricted_record(&relayed_url, false, retention_days).await;
        let loaded = first.close().await;
        assert!(matches!(loaded, Ok(ConditionalStore::Stored)), "{loaded:?}");
        let storage = &first.storage;
        let deleted = storage.delete_response(&first.id).await;
        deleted.expect("delete response");

        let (mut record, msg_id, rs_id) = response_with_output_items();
        let id = record.id.clone();
        let mut closed = record.raw_response.clone();
        closed["status"] = json!("completed");
        closed["store"] = json!(false);
        let open = json!({"id": id.0, "status": "in_progress", "store": false, "output": []});
        record.raw_response = open.clone();
        record.safety_identifier = Some(format!("sid_{}", id.0));
        let index_key = format!("safety:sid_{}:responses", id.0);
        let keys = [
            format!("response:{}", id.0),
            format!("output_item:{msg_id}"),
            format!("output_item:{rs_id}"),
        ];
        storage.store_response(record).await.expect("store");
        let moved = storage.update_response_object_if_open(&id, open).await;
        assert!(matches!(moved, Ok(ConditionalStore::Stored)), "{moved:?}");
        let left = pttl(&mut server, &keys[0]).await;
        assert!(retained.contains(&left), "an open record: {left} ms");

        first.user.rules(&denied).expect("refuse the commands");
        relay.cut_after("EVALSHA");
        let lost = storage
            .update_response_object_if_open(&id, closed.clone())
            .await;
        assert!(lost.is_err(), "the answer is lost: {lost:?}");
        for key in &keys {
            let left = pttl(&mut server, key).await;
            assert!((590_000..=600_000).contains(&left), "{key}: {left} ms");
            let _: () = redis::cmd("EXPIRE")
                .arg(key)
                .arg(300)
                .query_async(&mut server)
                .await
                .expect("shorten the window");
        }

        let second = storage.update_response_object_if_open(&id, closed).await;
        assert!(
            matches!(second, Ok(ConditionalStore::Closed(_))),
            "{second:?}"
        );
        storage
            .expire_response(&id, Duration::from_secs(600))
            .await
            .expect("expire");
        for key in &keys {
            let left = pttl(&mut server, key).await;
            assert!((290_000..=300_000).contains(&left), "{key}: {left} ms");
        }
        let left = pttl(&mut server, &index_key).await;
        assert!(retained.contains(&left), "the identifier index: {left} ms");
        storage.delete_response(&id).await.expect("delete response");
    }
}

/// A user of the server for one case; it goes with the value, also when an assertion fails.
struct ServerUser {
    client: redis::Client,
    name: String,
}

impl ServerUser {
    fn acl<T: redis::FromRedisValue>(&self, action: &str, rules: &[&str]) -> redis::RedisResult<T> {
        redis::cmd("ACL")
            .arg(action)
            .arg(&self.name)
            .arg(rules)
            .query(&mut self.client.get_connection()?)
    }

    fn rules(&self, rules: &[&str]) -> redis::RedisResult<()> {
        self.acl("SETUSER", rules)
    }

    /// Denies `command`, a command with its arguments, and has the server refuse it to this user.
    #[expect(
        clippy::expect_used,
        reason = "a helper of the tests below: a failure in one fails the test"
    )]
    fn deny(&self, command: &[&str]) {
        let rule = format!("-{}", command[0]);
        self.rules(&[&rule]).expect("deny the command");
        let mut connection = self.client.get_connection().expect("connect");
        let _: () = redis::cmd("AUTH")
            .arg(&self.name)
            .arg("pw")
            .query(&mut connection)
            .expect("become the user");
        let answer: redis::RedisResult<redis::Value> = redis::cmd(command[0])
            .arg(&command[1..])
            .query(&mut connection);
        assert!(
            matches!(&answer, Err(e) if e.code() == Some("NOPERM")),
            "{rule} denies nothing: {answer:?}"
        );
    }
}

/// Whether a script failed on a denied command: the words of Redis 7, then those of Redis 6. Only a
/// command outside a script answers `NOPERM`.
fn is_refusal<T: std::fmt::Debug>(
    answer: &Result<T, data_connector::ResponseStorageError>,
) -> bool {
    answer.as_ref().is_err_and(|e| {
        let text = e.to_string();
        text.contains("has no permissions to run") || text.contains("can't run this command")
    })
}

impl Drop for ServerUser {
    #[expect(
        clippy::print_stderr,
        reason = "a second panic here would hide the failed assertion"
    )]
    fn drop(&mut self) {
        let removed: redis::RedisResult<usize> = self.acl("DELUSER", &[]);
        if !matches!(removed, Ok(1)) {
            let left = format!("the user {} was not removed: {removed:?}", self.name);
            assert!(std::thread::panicking(), "{left}");
            eprintln!("{left}");
        }
    }
}

/// An open record behind a store that connects as a user of its own.
struct RestrictedRecord {
    user: ServerUser,
    storage: Arc<dyn ResponseStorage>,
    id: ResponseId,
    closed: serde_json::Value,
    key: String,
    item_key: String,
}

#[expect(
    clippy::expect_used,
    reason = "a helper of the tests below: a failure in one fails the test"
)]
async fn restricted_record(
    url: &str,
    store: bool,
    retention_days: Option<u64>,
) -> RestrictedRecord {
    let (mut record, msg_id, _) = response_with_output_items();
    let id = record.id.clone();
    let user = ServerUser {
        client: redis::Client::open(url).expect("a client for the rules"),
        name: format!("user_{}", id.0),
    };
    user.rules(&["on", ">pw", "~*", "+@all"])
        .expect("add a user");
    let mut user_url = url::Url::parse(url).expect("the server's URL");
    user_url
        .set_username(&user.name)
        .expect("a user in the URL");
    user_url.set_password(Some("pw")).expect("its password");
    let redis_cfg = RedisConfig {
        url: user_url.to_string(),
        pool_max: 1,
        op_timeout_secs: RedisConfig::default_op_timeout_secs(),
        schema: None,
        retention_days,
    };
    let storage = create_storage(StorageFactoryConfig {
        backend: &HistoryBackend::Redis,
        oracle: None,
        postgres: None,
        redis: Some(&redis_cfg),
        memory: None,
        hook: None,
    })
    .await
    .expect("failed to initialize Redis storage")
    .response_storage;
    let mut closed = record.raw_response.clone();
    closed["status"] = json!("completed");
    closed["store"] = json!(store);
    record.raw_response =
        json!({"id": id.0, "status": "in_progress", "store": store, "output": []});
    storage.store_response(record).await.expect("store");
    RestrictedRecord {
        user,
        storage,
        closed,
        key: format!("response:{}", id.0),
        item_key: format!("output_item:{msg_id}"),
        id,
    }
}

impl RestrictedRecord {
    async fn close(&self) -> Result<ConditionalStore, data_connector::ResponseStorageError> {
        let closed = self.closed.clone();
        self.storage
            .update_response_object_if_open(&self.id, closed)
            .await
    }

    #[expect(
        clippy::expect_used,
        reason = "a helper of the tests below: a failure in one fails the test"
    )]
    async fn status(&self) -> serde_json::Value {
        let current = self.storage.get_response(&self.id).await.expect("read");
        current.expect("the record").raw_response["status"].clone()
    }
}

/// `store: true` runs the plain conditional write, so it shows how a refused command ends without
/// the expiry in the same run.
#[tokio::test]
#[ignore = "requires a live Redis server; set DATA_CONNECTOR_TEST_REDIS_URL and run with -- --ignored"]
async fn a_refused_command_ends_an_unstored_close_as_it_ends_any_other_write() {
    let Some(url) = test_redis_url() else {
        return;
    };
    let mut server = redis::Client::open(url.as_str())
        .expect("a client for the test's own commands")
        .get_multiplexed_async_connection()
        .await
        .expect("connect");
    // Whole minutes left; -1 is no expiry, -2 no key.
    let mut left = async |record: &RestrictedRecord| {
        let mut left = [0; 2];
        for (left, key) in left.iter_mut().zip([&record.key, &record.item_key]) {
            let ms = pttl(&mut server, key).await;
            *left = if ms < 0 { ms } else { (ms + 59_999) / 60_000 };
        }
        left
    };
    const DAYS: Option<u64> = Some(RETENTION_DAYS);
    let hset = ["hset", "probe", "field", "value"].as_slice();
    let setex = ["setex", "probe", "1", "value"].as_slice();
    let set = ["set", "probe", "value"].as_slice();
    let expire = ["expire", "probe", "1"].as_slice();
    let pttl_command = ["pttl", "probe"].as_slice();
    let pexpire = ["pexpire", "probe", "1"].as_slice();
    // What refuses the command, the status, and what is left of the record and of the item key.
    for (retention_days, denied, refused_by, status, end) in [
        (DAYS, hset, "write", "in_progress", [1440, -2]),
        (DAYS, setex, "write", "completed", [1440, -2]),
        (DAYS, set, "nothing", "completed", [10, 10]),
        (DAYS, expire, "write", "completed", [1440, 1440]),
        (DAYS, pttl_command, "second call", "completed", [1440, 1440]),
        (DAYS, pexpire, "second call", "completed", [1440, 1440]),
        (None, hset, "write", "in_progress", [-1, -2]),
        (None, setex, "nothing", "completed", [10, 10]),
        (None, set, "write", "completed", [-1, -2]),
        (None, expire, "nothing", "completed", [10, 10]),
        (None, pttl_command, "second call", "completed", [-1, -1]),
        (None, pexpire, "second call", "completed", [-1, -1]),
    ] {
        for store in [true, false] {
            let case = format!(
                "store {store}, retention {retention_days:?}, {} denied",
                denied[0]
            );
            let record = restricted_record(&url, store, retention_days).await;
            record.user.deny(denied);

            let answer = record.close().await;
            if refused_by == "write" {
                assert!(is_refusal(&answer), "{case}: {answer:?}");
            } else {
                assert!(
                    matches!(answer, Ok(ConditionalStore::Stored)),
                    "{case}: {answer:?}"
                );
            }
            assert_eq!(record.status().await, status, "{case}");
            let after_write = if store && refused_by == "nothing" {
                retention_days.map_or([-1, -1], |_| [1440, 1440])
            } else {
                end
            };
            assert_eq!(left(&record).await, after_write, "{case}: after the write");

            if refused_by != "write" {
                let window = Duration::from_secs(600);
                let second = record.storage.expire_response(&record.id, window).await;
                if refused_by == "second call" {
                    assert!(is_refusal(&second), "{case}: {second:?}");
                } else {
                    assert!(second.is_ok(), "{case}: {second:?}");
                }
                assert_eq!(left(&record).await, end, "{case}: after the second call");
            }

            record.user.rules(&["+@all"]).expect("allow the command");
            if status == "in_progress" {
                let retried = record.close().await;
                assert!(
                    matches!(retried, Ok(ConditionalStore::Stored)),
                    "{case}: {retried:?}"
                );
            }
            let deleted = record.storage.delete_response(&record.id).await;
            deleted.expect("delete response");
        }
    }
}

#[expect(
    clippy::expect_used,
    reason = "a helper of the tests below: a failure in one fails the test"
)]
async fn pttl(server: &mut MultiplexedConnection, key: &str) -> i64 {
    redis::cmd("PTTL")
        .arg(key)
        .query_async(server)
        .await
        .expect("PTTL")
}

#[expect(
    clippy::expect_used,
    reason = "a helper of the tests below: a failure in one fails the test"
)]
async fn pttl_pair(server: &mut MultiplexedConnection, record: &str, index: &str) -> (i64, i64) {
    redis::pipe()
        .cmd("PTTL")
        .arg(record)
        .cmd("PTTL")
        .arg(index)
        .query_async(server)
        .await
        .expect("PTTL")
}

#[tokio::test]
#[ignore = "requires a live Redis server; set DATA_CONNECTOR_TEST_REDIS_URL and run with -- --ignored"]
async fn the_item_index_of_a_conversation_expires_with_its_items() {
    let Some(url) = test_redis_url() else {
        return;
    };
    let bundle = redis_bundle(&url)
        .await
        .expect("failed to initialize Redis storage");
    let mut server = redis::Client::open(url.as_str())
        .expect("a client for the test's own commands")
        .get_multiplexed_async_connection()
        .await
        .expect("connect");
    let conversations = bundle.conversation_storage;
    let conversation = conversations
        .create_conversation(NewConversation::default())
        .await
        .expect("create conversation");
    let items = bundle.conversation_item_storage;

    let nonce = &conversation.id.0;
    let ids: Vec<ConversationItemId> = ["a", "b", "c", "d"]
        .iter()
        .map(|s| ConversationItemId::from(format!("msg_{s}_{nonce}").as_str()))
        .collect();
    for id in &ids {
        items
            .create_item(NewConversationItem {
                id: Some(id.clone()),
                response_id: None,
                item_type: "message".to_string(),
                role: Some("user".to_string()),
                content: json!([]),
                status: Some("completed".to_string()),
                tenant: None,
            })
            .await
            .expect("create item");
    }
    let mut stamps = AddedAtSequence::new();
    let batch: Vec<_> = ids[..3]
        .iter()
        .map(|id| (id.clone(), stamps.next_added_at()))
        .collect();
    items
        .link_items(&conversation.id, &batch)
        .await
        .expect("link items");

    // The index's expiry was written after the item's with the same retention, so it goes no
    // earlier; the two reads are one round trip, a millisecond apart at most.
    let index_key = format!("conversation:{}:items", conversation.id.0);
    let (item_left, index_left) =
        pttl_pair(&mut server, &format!("item:{}", ids[2].0), &index_key).await;
    assert!(
        item_left > 0 && item_left <= RETENTION_MS,
        "the item hash carries the retention ({item_left} ms left)"
    );
    assert!(
        index_left > 0,
        "the item index carries the retention too; with none ({index_left}) it outlives every item it lists"
    );
    assert!(
        index_left <= RETENTION_MS && index_left + 50 >= item_left,
        "the index ({index_left} ms left) goes with its newest item ({item_left} ms left), not before"
    );

    tokio::time::sleep(Duration::from_millis(1_100)).await;
    items
        .link_item(&conversation.id, &ids[3], stamps.next_added_at())
        .await
        .expect("link item");
    let refreshed = pttl(&mut server, &index_key).await;
    assert!(
        refreshed > RETENTION_MS - 1_000,
        "a link refreshes the index's retention ({refreshed} ms left of {RETENTION_MS})"
    );

    let _: () = redis::cmd("PEXPIRE")
        .arg(format!("item:{}", ids[0].0))
        .arg(1)
        .query_async(&mut server)
        .await
        .expect("bring the first item's retention forward");
    tokio::time::sleep(Duration::from_millis(50)).await;
    let listed: Vec<ConversationItemId> = items
        .list_items(
            &conversation.id,
            ListParams {
                limit: 10,
                order: SortOrder::Asc,
                after: None,
            },
        )
        .await
        .expect("list items")
        .into_iter()
        .map(|item| item.id)
        .collect();
    assert_eq!(listed, ids[1..].to_vec(), "the items the retention left");
    assert!(items.get_item(&ids[0]).await.expect("get item").is_none());

    conversations
        .delete_conversation(&conversation.id)
        .await
        .expect("delete conversation");
}

#[tokio::test]
#[ignore = "requires a live Redis server; set DATA_CONNECTOR_TEST_REDIS_URL and run with -- --ignored"]
async fn the_identifier_index_expires_with_the_responses_it_indexes() {
    let Some(url) = test_redis_url() else {
        return;
    };
    let resp = redis_bundle(&url)
        .await
        .expect("failed to initialize Redis storage")
        .response_storage;
    let mut server = redis::Client::open(url.as_str())
        .expect("a client for the test's own commands")
        .get_multiplexed_async_connection()
        .await
        .expect("connect");

    let mut first = StoredResponse::new(None);
    let identifier = format!("sid_{}", first.id.0);
    first.safety_identifier = Some(identifier.clone());
    first.raw_response = json!({"id": first.id.0, "status": "completed", "output": []});
    let first_id = resp.store_response(first).await.expect("store the first");
    let mut second = StoredResponse::new(None);
    second.safety_identifier = Some(identifier.clone());
    second.raw_response = json!({"id": second.id.0, "status": "queued", "output": []});
    let second_id = resp
        .store_response(second.clone())
        .await
        .expect("store the second, queued");

    let index_key = format!("safety:{identifier}:responses");
    let (record_left, index_left) = pttl_pair(
        &mut server,
        &format!("response:{}", second_id.0),
        &index_key,
    )
    .await;
    assert!(
        record_left > 0 && record_left <= RETENTION_MS,
        "the record carries the retention ({record_left} ms left)"
    );
    assert!(
        index_left > 0,
        "the identifier index carries the retention too; with none ({index_left}) it outlives every response it lists"
    );
    assert!(
        index_left <= RETENTION_MS && index_left + 50 >= record_left,
        "the index ({index_left} ms left) goes with its newest record ({record_left} ms left), not before"
    );

    tokio::time::sleep(Duration::from_millis(1_100)).await;
    assert!(matches!(
        resp.update_response_object_if_open(
            &second_id,
            json!({"id": second.id.0, "status": "in_progress", "output": []})
        )
        .await
        .expect("conditional update"),
        ConditionalStore::Stored
    ));
    let refreshed = pttl(&mut server, &index_key).await;
    assert!(
        refreshed > RETENTION_MS - 1_000,
        "a status transition refreshes the index's retention ({refreshed} ms left of {RETENTION_MS})"
    );

    tokio::time::sleep(Duration::from_millis(1_100)).await;
    second.raw_response = json!({"id": second.id.0, "status": "completed", "output": []});
    assert!(matches!(
        resp.store_response_if_open(second)
            .await
            .expect("conditional store"),
        ConditionalStore::Stored
    ));
    let refreshed = pttl(&mut server, &index_key).await;
    assert!(
        refreshed > RETENTION_MS - 1_000,
        "a conditional store refreshes the index's retention ({refreshed} ms left of {RETENTION_MS})"
    );

    let _: () = redis::cmd("PEXPIRE")
        .arg(format!("response:{}", first_id.0))
        .arg(1)
        .query_async(&mut server)
        .await
        .expect("bring the first record's retention forward");
    tokio::time::sleep(Duration::from_millis(50)).await;
    let listed: Vec<ResponseId> = resp
        .list_identifier_responses(&identifier, None, None)
        .await
        .expect("list the identifier's responses")
        .into_iter()
        .map(|response| response.id)
        .collect();
    assert_eq!(
        listed,
        vec![second_id.clone()],
        "the record the retention left"
    );
    let members: i64 = redis::cmd("ZCARD")
        .arg(&index_key)
        .query_async(&mut server)
        .await
        .expect("ZCARD");
    assert_eq!(
        members, 1,
        "the listing dropped the entry of the record that is gone"
    );

    resp.delete_response(&second_id)
        .await
        .expect("delete response");
}

#[tokio::test]
#[ignore = "requires a live Redis server; set DATA_CONNECTOR_TEST_REDIS_URL and run with -- --ignored"]
async fn expire_response_tightens_missing_or_longer_ttl_and_never_extends() {
    let Some(url) = test_redis_url() else {
        return;
    };
    let resp = redis_bundle(&url)
        .await
        .expect("failed to initialize Redis storage")
        .response_storage;
    let client = redis::Client::open(url.as_str()).expect("client");
    let mut server = client
        .get_multiplexed_async_connection()
        .await
        .expect("connect");

    let missing_id = ResponseId::from(format!("resp_missing_{}", StoredResponse::new(None).id.0));
    resp.expire_response(&missing_id, Duration::from_secs(600))
        .await
        .expect("expire missing response");
    assert_eq!(
        pttl(&mut server, &format!("response:{}", missing_id.0)).await,
        -2
    );

    let (stored, msg_id, rs_id) = response_with_output_items();
    let id = resp.store_response(stored).await.expect("store response");
    let keys = [
        format!("response:{}", id.0),
        format!("output_item:{msg_id}"),
        format!("output_item:{rs_id}"),
    ];
    resp.expire_response(&id, Duration::from_secs(600))
        .await
        .expect("tighten to 600 s");
    for key in &keys {
        let left = pttl(&mut server, key).await;
        assert!(left > 0 && left <= 600_000, "{key}: {left} ms");
    }

    resp.expire_response(&id, Duration::from_secs(300))
        .await
        .expect("tighten to 300 s");
    let mut before = Vec::with_capacity(keys.len());
    for key in &keys {
        let left = pttl(&mut server, key).await;
        assert!(left > 0 && left <= 300_000, "{key}: {left} ms");
        before.push(left);
    }

    resp.expire_response(&id, Duration::from_secs(600))
        .await
        .expect("later 600 s call");
    for (key, prev) in keys.iter().zip(&before) {
        let after = pttl(&mut server, key).await;
        assert!(
            after > 0 && after <= *prev,
            "{key} extended from {prev} ms to {after} ms"
        );
    }

    for key in &keys {
        let _: () = redis::cmd("PEXPIRE")
            .arg(key)
            .arg(1_300)
            .query_async(&mut server)
            .await
            .expect("seed 1300 ms PEXPIRE");
    }
    resp.expire_response(&id, Duration::from_secs(1))
        .await
        .expect("tighten 1300 ms to 1000 ms");
    for key in &keys {
        let left = pttl(&mut server, key).await;
        assert!(
            left > 0 && left <= 1_000,
            "{key}: expected <= 1000 ms, got {left} ms"
        );
    }

    resp.expire_response(&id, Duration::ZERO)
        .await
        .expect("clamp Duration::ZERO to 1 ms");
    for key in &keys {
        let left = pttl(&mut server, key).await;
        assert!(left == -2 || (0..=1).contains(&left), "{key}: {left} ms");
    }
    resp.delete_response(&id).await.expect("delete response");

    let no_ttl_cfg = RedisConfig {
        url,
        pool_max: 2,
        op_timeout_secs: RedisConfig::default_op_timeout_secs(),
        schema: None,
        retention_days: None,
    };
    let no_ttl_resp = create_storage(StorageFactoryConfig {
        backend: &HistoryBackend::Redis,
        oracle: None,
        postgres: None,
        redis: Some(&no_ttl_cfg),
        memory: None,
        hook: None,
    })
    .await
    .expect("initialize no-retention Redis storage")
    .response_storage;
    let (persist, p_msg, p_rs) = response_with_output_items();
    let persist_id = no_ttl_resp
        .store_response(persist)
        .await
        .expect("store persistent response");
    let persist_keys = [
        format!("response:{}", persist_id.0),
        format!("output_item:{p_msg}"),
        format!("output_item:{p_rs}"),
    ];
    for key in &persist_keys {
        assert_eq!(pttl(&mut server, key).await, -1, "{key}");
    }
    no_ttl_resp
        .expire_response(&persist_id, Duration::from_secs(600))
        .await
        .expect("set 600 s on persistent response");
    for key in &persist_keys {
        let left = pttl(&mut server, key).await;
        assert!(left > 0 && left <= 600_000, "{key}: {left} ms");
    }
    no_ttl_resp
        .delete_response(&persist_id)
        .await
        .expect("delete persistent response");
}
