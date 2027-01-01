use serde_json::json;

use super::*;

#[test]
fn output_item_ids_reads_the_output_array_only() {
    let raw = json!({
        "id": "resp_1",
        "output": [
            {"type": "reasoning", "id": "rs_1"},
            {"type": "message", "id": "msg_1"},
            {"type": "message"}
        ]
    });
    assert_eq!(output_item_ids(&raw), vec!["rs_1", "msg_1"]);
    assert!(output_item_ids(&json!({"id": "resp_2"})).is_empty());
    assert!(output_item_ids(&Value::Null).is_empty());
}

#[test]
fn link_scores_a_microsecond_apart_keep_their_order() {
    let base = DateTime::from_timestamp_micros(1_700_000_000_123_456).unwrap();
    let later = base + chrono::TimeDelta::microseconds(1);
    assert!(link_score(base) < link_score(later));
    assert!(link_score(later) < link_score(later + chrono::TimeDelta::microseconds(1)));
}

#[test]
fn link_score_of_a_whole_millisecond_is_its_millisecond_count() {
    // The score links were stored with before, so stored and new links sort together.
    let whole = DateTime::from_timestamp_millis(1_700_000_000_123).unwrap();
    assert_eq!(
        link_score(whole).to_bits(),
        1_700_000_000_123.0_f64.to_bits()
    );
}

#[test]
fn create_item_script_answers_an_existing_hash_and_writes_only_a_missing_one() {
    let script = CREATE_ITEM_SCRIPT;
    let answered = script
        .find(
            "if redis.call('EXISTS', KEYS[1]) == 1 then return redis.call('HGETALL', KEYS[1]) end",
        )
        .expect("an existing hash is answered as it is");
    for write in [
        "for i = 2, #ARGV - 1, 2 do redis.call('HSET', KEYS[1], ARGV[i], ARGV[i + 1]) end",
        "if ARGV[1] ~= '' then redis.call('EXPIRE', KEYS[1], ARGV[1]) end",
    ] {
        let at = script
            .find(write)
            .unwrap_or_else(|| panic!("the script writes: {write}"));
        assert!(
            at > answered,
            "written only past the existence check: {write}"
        );
    }
    assert!(script.trim_end().ends_with("return {}"));
}

#[test]
fn store_if_open_script_writes_an_existing_hash_without_a_status_and_refuses_a_missing_one() {
    let script = store_if_open_script();
    assert!(script.contains("if ARGV[1] ~= '' then raw = redis.call('HGET', KEYS[1], ARGV[1]) end"));
    assert!(script
        .contains("if not raw and redis.call('EXISTS', KEYS[1]) == 0 then return 'missing' end"));
    assert!(script.contains(
        "if status == 'completed' or status == 'incomplete' or status == 'failed' or \
             status == 'cancelled' then return 'closed' end"
    ));
    assert!(script.trim_end().ends_with("return 'stored'"));
}

#[test]
fn store_if_open_script_writes_the_output_item_keys_and_the_expiry_with_the_fields() {
    let script = store_if_open_script();
    let check = script.find("return 'closed'").expect("the status check");
    for write in [
        "for i = 7, #ARGV - 1, 2 do redis.call('HSET', KEYS[1], ARGV[i], ARGV[i + 1]) end",
        "for k = 2, items do",
        "if ARGV[5] == '' then redis.call('SET', KEYS[k], ARGV[4]) \
             else redis.call('SETEX', KEYS[k], ARGV[5], ARGV[4]) end",
        "if ARGV[5] ~= '' then redis.call('EXPIRE', KEYS[1], ARGV[5]) end",
    ] {
        let at = script
            .find(write)
            .unwrap_or_else(|| panic!("the script writes: {write}"));
        assert!(at > check, "written after the status check: {write}");
    }
    assert!(script.trim_end().ends_with("return 'stored'"));
}

#[test]
fn close_unstored_script_adds_only_the_expiry_script_and_lets_only_that_fail() {
    let script = close_unstored_script();
    let store = format!("local function store() {} end", store_if_open_script());
    let expire = format!("local function expire(KEYS, ARGV) {EXPIRE_IF_EARLIER_SCRIPT} end");
    let rest = script.replacen(&store, "", 1).replacen(&expire, "", 1);
    assert_eq!(
        rest.len(),
        script.len() - store.len() - expire.len(),
        "both scripts are taken as they are: {script}"
    );
    assert!(!rest.contains("redis."), "no command of its own: {rest}");
    let stored = rest.find("local outcome = store()\nif outcome == 'stored' then");
    let soft = rest
        .find("pcall(function()\n    for k = #KEYS, 1, -1 do expire({KEYS[k]}, {'600000'}) end");
    assert!(
        stored.is_some() && stored < soft,
        "the expiry follows a stored object, the hash last: {rest}"
    );
    assert!(rest.trim_end().ends_with("return outcome"));
}

#[test]
fn store_script_writes_the_identifier_entry_in_the_run_of_the_record() {
    let script = store_script(false);
    let check = script.find("return 'held'").expect("the tenant check");
    for write in [
        "if ARGV[6] ~= '' then items = items - 1 end",
        "redis.call('ZADD', KEYS[#KEYS], ARGV[6], ARGV[4])",
        "if ARGV[5] ~= '' then redis.call('EXPIRE', KEYS[#KEYS], ARGV[5]) end",
    ] {
        let at = script
            .find(write)
            .unwrap_or_else(|| panic!("the script writes: {write}"));
        assert!(at > check, "written after the tenant check: {write}");
    }
    assert!(script.trim_end().ends_with("return 'stored'"));
}

#[test]
fn both_store_scripts_leave_a_hash_of_another_tenant_as_it_is() {
    let held = "if ARGV[2] ~= '' and redis.call('EXISTS', KEYS[1]) == 1 then
  local held = redis.call('HGET', KEYS[1], ARGV[2])
  if (held and ('=' .. held) or '') ~= ARGV[3] then return 'held' end
end";
    for (script, checks_status) in [(store_script(false), false), (store_if_open_script(), true)] {
        let check = script
            .find(held)
            .unwrap_or_else(|| panic!("the tenant check: {script}"));
        let first_write = script.find("redis.call('HSET'").expect("the hash write");
        assert!(check < first_write, "the check runs before any write");
        assert_eq!(script.contains("return 'closed'"), checks_status);
        assert!(script.trim_end().ends_with("return 'stored'"));
    }
}

#[test]
fn take_out_gone_script_takes_an_id_out_only_while_its_record_is_gone() {
    let script = TAKE_OUT_GONE_SCRIPT;
    let check = "if redis.call('EXISTS', KEYS[i + 1]) == 0 then";
    let take = "redis.call('ZREM', KEYS[1], ARGV[i])";
    let checked = script
        .find(check)
        .expect("the record of each id is looked for");
    let taken = script.find(take).expect("an id is taken out of the index");
    assert!(
        taken > checked,
        "taken out only past the check of its record"
    );
    assert!(
        script.contains(&format!("for i = 1, #ARGV do {check} {take} end end")),
        "the check guards the take-out of every id: {script}"
    );
    assert_eq!(
        script.matches("'ZREM'").count(),
        1,
        "one take-out, the guarded one"
    );
}

#[test]
fn the_scripts_built_once_carry_the_hash_of_their_texts() {
    for (built, text) in [
        (&*STORE, store_script(false)),
        (&*STORE_IF_OPEN, store_if_open_script()),
        (&*CREATE_ITEM, CREATE_ITEM_SCRIPT.to_string()),
        (&*EXPIRE_IF_EARLIER, EXPIRE_IF_EARLIER_SCRIPT.to_string()),
    ] {
        assert_eq!(
            built.get_hash(),
            redis::Script::new(&text).get_hash(),
            "the script built once is the script of its text: {text}"
        );
    }
}

#[test]
fn expire_if_earlier_script_tightens_only_missing_or_longer_ttls() {
    let script = EXPIRE_IF_EARLIER_SCRIPT;
    let check = script
        .find("if pttl == -1 or (pttl > 0 and ms < pttl) then")
        .expect("monotonic PTTL guard");
    let expire = script
        .find("return redis.call('PEXPIRE', KEYS[1], ARGV[1])")
        .expect("PEXPIRE call");
    assert!(script.contains("local pttl = redis.call('PTTL', KEYS[1])"));
    assert!(script.contains("local ms = tonumber(ARGV[1])"));
    assert_eq!(script.matches("redis.call(").count(), 2);
    assert_eq!(script.matches("'PEXPIRE'").count(), 1);
    assert_eq!(script.matches("'EXPIRE'").count(), 0);
    assert!(expire > check);
    assert!(!script.contains("KEYS[2]"));
    assert!(script.trim_end().ends_with("return 0"));
}

#[tokio::test]
#[ignore = "requires a live Redis server; set DATA_CONNECTOR_TEST_REDIS_URL and run with -- --ignored"]
async fn the_take_out_keeps_an_id_whose_record_stands_and_takes_one_whose_record_is_gone() {
    let Ok(url) = std::env::var("DATA_CONNECTOR_TEST_REDIS_URL") else {
        return;
    };
    let storage = RedisResponseStorage::new(
        RedisStore::new(RedisConfig {
            url,
            pool_max: 1,
            op_timeout_secs: 5,
            schema: None,
            retention_days: None,
        })
        .expect("a pool is built without a connection"),
    );
    let mut conn = storage.conn().await.expect("connect");

    let run = StoredResponse::new(None).id.0;
    let index = storage.safety_key(&format!("sid_take_out_{run}"));
    let (stands, gone) = (format!("{run}_stands"), format!("{run}_gone"));
    let record = storage.response_key(&stands);
    redis::pipe()
        .zadd(&index, &stands, 1)
        .zadd(&index, &gone, 2)
        .hset(&record, "id", &stands)
        .query_async::<()>(&mut conn)
        .await
        .expect("the layout");

    storage
        .take_out_gone(&mut conn, &index, &[&stands, &gone])
        .await
        .expect("the take-out");
    let left: Vec<String> = conn.zrange(&index, 0, -1).await.expect("the index");
    assert_eq!(
        left,
        [stands.as_str()],
        "the id whose record stands stays, the id whose record is gone leaves"
    );

    conn.zrem::<_, _, ()>(&index, &stands)
        .await
        .expect("the plain take-out");
    let left: Vec<String> = conn.zrange(&index, 0, -1).await.expect("the index");
    assert!(
        left.is_empty(),
        "the plain take-out loses the id of a record that stands: {left:?}"
    );
    conn.del::<_, ()>(&record).await.expect("the record leaves");
}

#[tokio::test]
#[ignore = "requires a live Redis server; set DATA_CONNECTOR_TEST_REDIS_URL and run with -- --ignored"]
async fn a_response_stored_again_under_another_identifier_leaves_the_reach_of_the_first() {
    let Ok(url) = std::env::var("DATA_CONNECTOR_TEST_REDIS_URL") else {
        return;
    };
    let storage = RedisResponseStorage::new(
        RedisStore::new(RedisConfig {
            url,
            pool_max: 1,
            op_timeout_secs: 5,
            schema: None,
            retention_days: None,
        })
        .expect("a pool is built without a connection"),
    );

    let mut response = StoredResponse::new(None);
    let run = response.id.0.clone();
    let (first, second) = (format!("sid_first_{run}"), format!("sid_second_{run}"));
    for identifier in [&first, &second] {
        response.safety_identifier = Some(identifier.clone());
        storage
            .store_response(response.clone())
            .await
            .expect("a store");
    }
    // The pool holds one connection, so this read gives it back before the store asks for it again.
    let index = storage.safety_key(&first);
    let left: Vec<String> = {
        let mut conn = storage.conn().await.expect("connect");
        conn.zrange(&index, 0, -1).await.expect("the index")
    };
    assert_eq!(
        left,
        [run.as_str()],
        "the id stays in the index of the first"
    );

    let listed = storage
        .list_identifier_responses(&first, None, None)
        .await
        .expect("the list by the first");
    assert!(
        listed.is_empty(),
        "the list by the first answers a response of the second"
    );
    let went = storage
        .delete_identifier_responses(&first, None)
        .await
        .expect("the delete by the first");
    assert_eq!(
        went, 0,
        "the delete by the first takes a response of the second"
    );
    let read = storage
        .get_response(&response.id)
        .await
        .expect("the read by id");
    assert_eq!(
        read.and_then(|stored| stored.safety_identifier),
        Some(second.clone()),
        "the record stands and holds the second"
    );
    let listed = storage
        .list_identifier_responses(&second, None, None)
        .await
        .expect("the list by the second");
    let listed: Vec<&str> = listed.iter().map(|stored| stored.id.0.as_str()).collect();
    assert_eq!(listed, [run.as_str()], "the list by the second answers it");

    let went = storage
        .delete_identifier_responses(&second, None)
        .await
        .expect("the delete by the second");
    assert_eq!(went, 1, "the delete by the second takes it");
    let mut conn = storage.conn().await.expect("connect");
    conn.del::<_, ()>(&index)
        .await
        .expect("the index of the first leaves");
}

fn server_error(line: &str) -> redis::RedisError {
    redis::parse_redis_value(format!("-{line}\r\n").as_bytes())
        .and_then(redis::Value::extract_error)
        .expect_err("an error line")
}

#[test]
fn an_error_counts_as_answered_by_the_server_whatever_its_code() {
    for answer in [
        "CROSSSLOT Keys in request don't hash to the same slot",
        "NOPERM this user has no permissions to run the 'evalsha' command",
        "ERR unknown command 'EVALSHA', with args beginning with: 'abc' '2'",
        "ERR value is not an integer or out of range",
        "READONLY You can't write against a read only replica.",
    ] {
        assert!(
            server_answered(&server_error(answer)),
            "an answer: {answer}"
        );
    }
    // Codes the client has no kind for.
    for answer in [
        "BUSY Redis is busy running a script. You can only call SCRIPT KILL or SHUTDOWN NOSAVE.",
        "WRONGTYPE Operation against a key holding the wrong kind of value",
    ] {
        let answer = server_error(answer);
        assert_eq!(answer.kind(), redis::ErrorKind::Extension);
        assert!(server_answered(&answer), "an answer: {answer}");
    }
}

#[test]
fn a_failure_without_an_answer_does_not_count_as_answered_by_the_server() {
    for kind in [std::io::ErrorKind::BrokenPipe, std::io::ErrorKind::TimedOut] {
        let lost = redis::RedisError::from(std::io::Error::new(kind, "no answer came"));
        assert!(!server_answered(&lost), "no answer: {kind:?}");
    }
    let client = redis::RedisError::from((redis::ErrorKind::Client, "an error of the client"));
    assert!(
        !server_answered(&client),
        "no answer: an error of the client"
    );
}

#[tokio::test]
#[ignore = "requires a live Redis server; set DATA_CONNECTOR_TEST_REDIS_URL and run with -- --ignored"]
async fn an_error_answer_to_the_take_out_script_is_followed_by_the_plain_take_out() {
    let Ok(url) = std::env::var("DATA_CONNECTOR_TEST_REDIS_URL") else {
        return;
    };
    let storage = RedisResponseStorage::new(
        RedisStore::new(RedisConfig {
            url,
            pool_max: 1,
            op_timeout_secs: 5,
            schema: None,
            retention_days: None,
        })
        .expect("a pool is built without a connection"),
    );
    let mut conn = storage.conn().await.expect("connect");

    let run = StoredResponse::new(None).id.0;
    let index = storage.safety_key(&format!("sid_answered_{run}"));
    let gone = format!("{run}_gone");
    redis::pipe()
        .zadd(&index, &gone, 1)
        .query_async::<()>(&mut conn)
        .await
        .expect("the layout");

    storage
        .take_out_gone_by(&mut conn, "return 0", &index, &[&gone])
        .await
        .expect("a script that runs");
    let left: Vec<String> = conn.zrange(&index, 0, -1).await.expect("the index");
    assert_eq!(
        left,
        [gone.as_str()],
        "no plain take-out behind a script that ran"
    );

    for answer in [
        "CROSSSLOT Keys in request do not hash to the same slot",
        "ERR this case fails the script",
        "BUSY this case answers a code the client has no kind for",
    ] {
        redis::pipe()
            .zadd(&index, &gone, 1)
            .query_async::<()>(&mut conn)
            .await
            .expect("the layout");
        storage
            .take_out_gone_by(
                &mut conn,
                &format!("return redis.error_reply('{answer}')"),
                &index,
                &[&gone],
            )
            .await
            .expect("the plain take-out behind the error answer");
        let left: Vec<String> = conn.zrange(&index, 0, -1).await.expect("the index");
        assert!(
            left.is_empty(),
            "the plain take-out follows the answer {answer}: {left:?}"
        );
    }
}

#[test]
fn the_object_field_argument_is_empty_when_the_schema_skips_the_column() {
    let storage = |schema: Option<SchemaConfig>| {
        RedisResponseStorage::new(
            RedisStore::new(RedisConfig {
                url: "redis://127.0.0.1:1/0".to_string(),
                pool_max: 1,
                op_timeout_secs: 1,
                schema,
                retention_days: None,
            })
            .expect("a pool is built without a connection"),
        )
    };
    assert_eq!(storage(None).object_field_arg(), "raw_response");
    let mut mapped = SchemaConfig::default();
    mapped
        .responses
        .columns
        .insert("raw_response".to_string(), "payload".to_string());
    assert_eq!(storage(Some(mapped)).object_field_arg(), "payload");
    let mut skipped = SchemaConfig::default();
    skipped
        .responses
        .skip_columns
        .insert("raw_response".to_string());
    assert_eq!(storage(Some(skipped)).object_field_arg(), "");
}

#[test]
fn the_retention_in_seconds_is_the_configured_days() {
    let store = |retention_days: Option<u64>| {
        RedisStore::new(RedisConfig {
            url: "redis://127.0.0.1:1/0".to_string(),
            pool_max: 1,
            op_timeout_secs: 1,
            schema: None,
            retention_days,
        })
        .expect("a pool is built without a connection")
    };
    assert_eq!(store(Some(2)).retention_seconds(), Some(172_800));
    assert_eq!(store(None).retention_seconds(), None);
}

#[test]
fn retention_seconds_never_overflows_or_produces_negative_ttl() {
    let make_cfg = |retention_days: Option<u64>| RedisConfig {
        url: "redis://127.0.0.1:1/0".to_string(),
        pool_max: 1,
        op_timeout_secs: 1,
        schema: None,
        retention_days,
    };
    assert!(RedisStore::new(make_cfg(Some(0))).is_err());
    assert!(RedisStore::new(make_cfg(Some(MAX_RETENTION_DAYS + 1))).is_err());
    assert!(RedisStore::new(make_cfg(Some(u64::MAX))).is_err());

    let mut store =
        RedisStore::new(make_cfg(Some(MAX_RETENTION_DAYS))).expect("max retention days is valid");
    assert_eq!(MAX_RETENTION_SECONDS, 4_611_686_018_371_200);
    assert_eq!(store.retention_seconds(), Some(MAX_RETENTION_SECONDS));
    assert!(MAX_RETENTION_SECONDS.checked_mul(1_000).is_some());

    store.retention_days = Some(0);
    assert_eq!(store.retention_seconds(), Some(86_400));

    for days in [
        MAX_RETENTION_DAYS + 1,
        (i64::MAX as u64) / SECONDS_PER_DAY + 1,
        u64::MAX / SECONDS_PER_DAY + 1,
        u64::MAX,
    ] {
        store.retention_days = Some(days);
        let secs = store.retention_seconds().expect("retention set");
        assert_eq!(secs, MAX_RETENTION_SECONDS, "days={days}");
        assert!(secs > 0, "TTL must stay positive for days={days}");
    }
}

#[tokio::test]
async fn create_conversation_expires_with_bounded_retention_seconds() {
    let (url, state) = spawn_fake_redis().await;
    for (retention_days, expected_ttl) in [
        (Some(2), Some(172_800)),
        (Some(MAX_RETENTION_DAYS), Some(MAX_RETENTION_SECONDS)),
        (None, None),
    ] {
        state.lock().commands.clear();
        let store = RedisStore::new(RedisConfig {
            url: url.clone(),
            pool_max: 2,
            op_timeout_secs: 5,
            schema: None,
            retention_days,
        })
        .expect("valid redis config");
        let mut idx_pipe = redis::pipe();
        idx_pipe.cmd("PING").ignore();
        store.expire_index(&mut idx_pipe, "idx:test");
        let mut conn = store.pool.get().await.expect("fake redis conn");
        idx_pipe
            .query_async::<()>(&mut conn)
            .await
            .expect("expire_index pipeline succeeds");
        let idx_expires: Vec<_> = state
            .lock()
            .commands
            .iter()
            .filter(|(cmd, k, _)| cmd == "EXPIRE" && k == "idx:test")
            .map(|(_, _, secs)| *secs)
            .collect();
        match expected_ttl {
            Some(secs) => assert_eq!(idx_expires, vec![secs], "expire_index {retention_days:?}"),
            None => assert!(idx_expires.is_empty(), "None expire_index emits no EXPIRE"),
        }
        let convs = RedisConversationStorage::new(store);
        let created = convs
            .create_conversation(NewConversation {
                id: None,
                metadata: None,
                tenant: None,
            })
            .await
            .expect("create_conversation succeeds");
        let key = format!("conversation:{}", created.id.0);
        let expires: Vec<_> = state
            .lock()
            .commands
            .iter()
            .filter(|(cmd, k, _)| cmd == "EXPIRE" && k == &key)
            .map(|(_, _, secs)| *secs)
            .collect();
        match expected_ttl {
            Some(secs) => assert_eq!(expires, vec![secs], "retention_days={retention_days:?}"),
            None => assert!(expires.is_empty(), "None retention must not emit EXPIRE"),
        }
    }
}

#[test]
fn a_read_of_the_index_asks_no_count_it_cannot_hold() {
    let largest = isize::MAX.unsigned_abs();
    for (limit, behind_cursor, asked) in [
        (0, false, 1),
        (100, false, 101),
        (100, true, 132),
        (largest - 1, false, isize::MAX),
        (largest, false, isize::MAX),
        (largest - 32, true, isize::MAX),
        (largest - 31, true, isize::MAX),
        (largest + 1, false, isize::MAX),
        (usize::MAX - 31, true, isize::MAX),
        (usize::MAX, true, isize::MAX),
        (usize::MAX, false, isize::MAX),
    ] {
        assert_eq!(
            index_count(limit, behind_cursor),
            asked,
            "limit {limit}, behind a cursor: {behind_cursor}"
        );
    }
}

struct ScriptedIndex {
    links: Vec<(String, bool)>,
    ties: usize,
    leaves: Option<&'static str>,
    moves: Option<&'static str>,
    newer: usize,
    newest_first: bool,
    asked: Vec<usize>,
    counted: usize,
}

impl LinkReads for ScriptedIndex {
    fn newest_first(&self) -> bool {
        self.newest_first
    }

    async fn links(
        &mut self,
        after: Option<&str>,
        count: usize,
        skip: usize,
    ) -> ConversationItemResult<Links> {
        if self.asked.len() == 1 {
            self.links
                .retain(|(id, _)| Some(id.as_str()) != self.leaves);
            let moves = self.moves;
            if let Some(at) = self
                .links
                .iter()
                .position(|(id, _)| Some(id.as_str()) == moves)
            {
                let link = self.links.remove(at);
                let end = self.links.len() - self.newer;
                self.links.insert(end, link);
            }
        }
        self.asked.push(count);
        let cursor = after.and_then(|after| self.links.iter().position(|(id, _)| id == after));
        let from = cursor.map_or(0, |at| at.saturating_sub(self.ties) + skip);
        let asked = index_count(count, cursor.is_some()).unsigned_abs();
        let ids: Vec<String> = self
            .links
            .iter()
            .skip(from)
            .take(asked)
            .map(|(id, _)| id.clone())
            .collect();
        Ok(Links {
            full: ids.len() >= asked,
            behind_cursor: cursor.is_some(),
            ids,
        })
    }

    async fn tied(&mut self, after: &str) -> ConversationItemResult<Tied> {
        self.counted += 1;
        let cursor = self.links.iter().position(|(id, _)| id == after);
        Ok(cursor.map_or_else(Tied::default, |at| Tied {
            links: at.min(self.ties) + 1,
            before: at.min(self.ties),
        }))
    }

    async fn rows(
        &mut self,
        ids: &[String],
        items: &mut Vec<ConversationItem>,
        limit: usize,
    ) -> ConversationItemResult<usize> {
        let mut live = 0;
        for id in ids {
            if !self.links.iter().any(|(link, there)| link == id && *there) {
                continue;
            }
            live += 1;
            if items.len() < limit {
                items.push(ConversationItem {
                    id: ConversationItemId(id.clone()),
                    response_id: None,
                    item_type: "message".to_string(),
                    role: None,
                    content: Value::Null,
                    status: None,
                    created_at: DateTime::UNIX_EPOCH,
                    tenant: None,
                });
            }
        }
        Ok(live)
    }
}

#[tokio::test]
async fn a_list_read_goes_on_past_rows_that_expired() {
    let live = |id: &str| (id.to_string(), true);
    let expired = |id: &str| (id.to_string(), false);
    let script = |links| ScriptedIndex {
        links,
        ties: 0,
        leaves: None,
        moves: None,
        newer: 0,
        newest_first: false,
        asked: Vec::new(),
        counted: 0,
    };
    let abxc = || vec![live("A"), live("B"), expired("X"), live("C")];
    let all_live = || vec![live("A"), live("B"), live("C"), live("D")];
    let run = |head: &[(String, bool)], expired_rows: usize, tail: &[&str]| {
        let mut links = head.to_vec();
        links.extend((0..expired_rows).map(|i| expired(&format!("X{i}"))));
        links.extend(tail.iter().map(|id| live(id)));
        links
    };
    let tied = || {
        let mut links: Vec<_> = (0..32).map(|i| live(&format!("S{i}"))).collect();
        links.extend([live("K"), live("A"), live("B")]);
        links
    };
    let bs: Vec<String> = (1..=32).map(|i| format!("B{i}")).collect();
    let acb: Vec<&str> = ["A", "C"]
        .into_iter()
        .chain(bs.iter().map(String::as_str))
        .collect();
    let acb_rows = acb.join(" ");
    let stride = EXPIRED_STRIDE;

    for (case, mut index, after, limit, rows, further) in [
        (
            "the count is met by the first batch",
            script(abxc()),
            None,
            2,
            "A B",
            vec![],
        ),
        (
            "an expired row in the last batch of the index",
            script(abxc()),
            Some("B"),
            2,
            "C",
            vec![],
        ),
        (
            "a cursor the index does not hold reads from the start",
            script(abxc()),
            Some("Q"),
            2,
            "A B",
            vec![],
        ),
        (
            "a row behind an expired one",
            script(abxc()),
            None,
            3,
            "A B C",
            vec![stride],
        ),
        (
            "a row behind an expired one, behind a cursor",
            script(vec![
                live("K"),
                live("A"),
                live("B"),
                expired("X"),
                live("C"),
            ]),
            Some("K"),
            3,
            "A B C",
            vec![stride],
        ),
        (
            "a first batch of expired rows alone",
            script(vec![expired("X"), live("A")]),
            None,
            1,
            "A",
            vec![stride],
        ),
        (
            "no expired row, the index ends short of the count",
            script(all_live()),
            None,
            9,
            "A B C D",
            vec![],
        ),
        (
            "no expired row, behind a cursor",
            script(all_live()),
            Some("A"),
            2,
            "B C",
            vec![],
        ),
        (
            "no expired row, a short batch behind a cursor that shares its score goes on",
            ScriptedIndex {
                ties: 32,
                ..script(tied())
            },
            Some("K"),
            2,
            "A B",
            vec![stride],
        ),
        (
            "a further batch asks the rows owed past a stride",
            script(run(&[], 34, &["A", "B"])),
            None,
            34,
            "A B",
            vec![34],
        ),
        (
            "a further batch builds no row past the count",
            script(vec![live("A"), expired("X"), live("B"), live("C")]),
            None,
            2,
            "A B",
            vec![stride],
        ),
        (
            "the count met in a further batch ends the read",
            script(run(&[live("A"), expired("X"), live("B")], 33, &["Z"])),
            None,
            2,
            "A B",
            vec![stride],
        ),
        (
            "a run of expired rows one short of a further batch",
            script(run(&[live("A")], 33, &["Z"])),
            None,
            3,
            "A Z",
            vec![stride],
        ),
        (
            "a further batch with no live row",
            script(run(&[live("A")], 34, &["Z"])),
            None,
            3,
            "A",
            vec![stride],
        ),
        (
            "the last link of a batch leaves the index",
            ScriptedIndex {
                leaves: Some("X"),
                ..script(abxc())
            },
            None,
            3,
            "A B",
            vec![stride],
        ),
        (
            "a link written again behind the cursor is listed once",
            ScriptedIndex {
                moves: Some("A"),
                ..script(vec![expired("X"), live("A"), live("B"), expired("Y")])
            },
            None,
            3,
            "A B",
            vec![stride],
        ),
        (
            "newest first, a batch that ends in an expired row behind a live one ends the read",
            ScriptedIndex {
                newest_first: true,
                ..script(run(&[live("A"), live("B")], 2, &[]))
            },
            None,
            3,
            "A B",
            vec![],
        ),
        (
            "newest first, a batch that ends in a live row goes on past an expired one",
            ScriptedIndex {
                newest_first: true,
                ..script(vec![live("A"), expired("X"), live("B"), live("C")])
            },
            None,
            3,
            "A B C",
            vec![stride],
        ),
        (
            "newest first, a first batch of expired rows alone asks one further batch",
            ScriptedIndex {
                newest_first: true,
                ..script(vec![expired("X"), live("A")])
            },
            None,
            1,
            "A",
            vec![stride],
        ),
        (
            "a further batch left short by a link listed already goes on",
            ScriptedIndex {
                moves: Some("A"),
                newer: 1,
                ..script(run(&[], 32, &acb))
            },
            None,
            34,
            acb_rows.as_str(),
            vec![stride, stride],
        ),
        (
            "a link listed already that ends a batch is not read again",
            ScriptedIndex {
                moves: Some("A"),
                newer: 32,
                ..script(run(
                    &[expired("X"), live("A"), live("B"), expired("P"), live("C")],
                    61,
                    &["Z"],
                ))
            },
            None,
            4,
            "A B C Z",
            vec![stride, stride],
        ),
    ] {
        let (items, _) = list_walk(&mut index, after.map(str::to_string), limit)
            .await
            .unwrap();
        let ids: Vec<&str> = items.iter().map(|item| item.id.0.as_str()).collect();
        let asked = [vec![limit], further].concat();
        assert_eq!(
            (ids.join(" "), index.asked),
            (rows.to_string(), asked),
            "{case}"
        );
    }
}

#[tokio::test]
async fn a_list_read_says_the_list_ended_only_behind_its_last_link() {
    let script = |links: &str, ties, leaves| ScriptedIndex {
        links: links
            .split_whitespace()
            .map(|id| (id.to_string(), !id.starts_with('X')))
            .collect(),
        ties,
        leaves,
        moves: None,
        newer: 0,
        newest_first: false,
        asked: Vec::new(),
        counted: 0,
    };
    let run_of_33: String = (0..33).map(|i| format!("X{i} ")).collect();
    let tie: String = (1..=31)
        .map(|i| format!("X{i} "))
        .chain((1..=33).map(|i| format!("L{i} ")))
        .collect();
    let tied_rows: Vec<String> = (1..=33).map(|i| format!("L{i}")).collect();
    let tied_rows = tied_rows.join(" ");

    for (case, links, ties, leaves, after, limit, rows, ended) in [
        (
            "an expired row in the slot behind a page",
            "A B X C",
            0,
            None,
            None,
            2,
            "A B",
            false,
        ),
        (
            "33 expired rows behind a page",
            format!("A B {run_of_33}C").as_str(),
            0,
            None,
            None,
            2,
            "A B",
            false,
        ),
        (
            "links at one score",
            format!("{tie}C").as_str(),
            32,
            None,
            None,
            33,
            tied_rows.as_str(),
            false,
        ),
        (
            "a further batch reads a live row past the count",
            "A X B C",
            0,
            None,
            None,
            2,
            "A B",
            false,
        ),
        (
            "a further batch reads an expired link behind the last row",
            "A X B X2",
            0,
            None,
            None,
            2,
            "A B",
            false,
        ),
        (
            "a further batch ends on the last link",
            "A X X2 B",
            0,
            None,
            None,
            2,
            "A B",
            true,
        ),
        (
            "a link follows the page behind a cursor",
            "A B C D E",
            0,
            None,
            Some("B"),
            2,
            "C D",
            false,
        ),
        (
            "the last page behind a cursor is full",
            "A B C D",
            0,
            None,
            Some("B"),
            2,
            "C D",
            true,
        ),
        (
            "the first page holds the whole list exactly",
            "A B",
            0,
            None,
            None,
            2,
            "A B",
            true,
        ),
        (
            "a link follows a full first page",
            "A B C",
            0,
            None,
            None,
            2,
            "A B",
            false,
        ),
        (
            "a limit of 0 over an empty list",
            "",
            0,
            None,
            None,
            0,
            "",
            true,
        ),
        (
            "a limit of 0 over a list that holds a link",
            "A",
            0,
            None,
            None,
            0,
            "",
            false,
        ),
        (
            "the first page is short",
            "A B",
            0,
            None,
            None,
            3,
            "A B",
            true,
        ),
        ("the list is empty", "", 0, None, None, 2, "", true),
        (
            "no link stands behind the cursor",
            "A B",
            0,
            None,
            Some("B"),
            2,
            "",
            true,
        ),
        (
            "an expired link ends a short page",
            "A X",
            0,
            None,
            None,
            3,
            "A",
            false,
        ),
        (
            "the cursor of a further batch is the last row",
            "X A B",
            0,
            Some("B"),
            None,
            2,
            "A",
            true,
        ),
        (
            "the cursor of a further batch is an expired link",
            "A X B",
            0,
            Some("B"),
            None,
            2,
            "A",
            false,
        ),
        (
            "an expired row before the last link of a whole first page",
            "X A",
            0,
            None,
            None,
            2,
            "A",
            true,
        ),
        (
            "an expired last link of a whole first page",
            "A X",
            0,
            None,
            None,
            2,
            "A",
            false,
        ),
        (
            "the cursor of a further batch left the index",
            "A X B",
            0,
            Some("X"),
            None,
            2,
            "A",
            false,
        ),
    ] {
        let mut index = script(links, ties, leaves);
        let (items, said) = list_walk(&mut index, after.map(str::to_string), limit)
            .await
            .unwrap();
        let listed: Vec<&str> = items.iter().map(|item| item.id.0.as_str()).collect();
        assert_eq!((listed.join(" ").as_str(), said), (rows, ended), "{case}");
    }
}

struct LosesItsCursorUnderARead {
    index: ScriptedIndex,
    under: usize,
}

impl LinkReads for LosesItsCursorUnderARead {
    fn newest_first(&self) -> bool {
        self.index.newest_first()
    }

    async fn links(
        &mut self,
        after: Option<&str>,
        count: usize,
        skip: usize,
    ) -> ConversationItemResult<Links> {
        let nth = self.index.asked.len();
        let mut links = self.index.links(after, count, skip).await?;
        if let Some(cursor) = after.filter(|_| nth == self.under) {
            assert!(
                links.behind_cursor && !links.full,
                "the script: a short read"
            );
            links.ids.retain(|id| id != cursor);
            self.index.links.retain(|(id, _)| id != cursor);
        }
        Ok(links)
    }

    async fn tied(&mut self, after: &str) -> ConversationItemResult<Tied> {
        self.index.tied(after).await
    }

    async fn rows(
        &mut self,
        ids: &[String],
        items: &mut Vec<ConversationItem>,
        limit: usize,
    ) -> ConversationItemResult<usize> {
        self.index.rows(ids, items, limit).await
    }
}

#[tokio::test]
async fn a_list_read_whose_cursor_leaves_under_a_read_does_not_end_the_list() {
    let live = |id: &str| (id.to_string(), true);
    let expired = |id: &str| (id.to_string(), false);
    let mut said = Vec::new();
    for (links, after, under) in [
        (vec![live("K"), live("A"), live("B")], Some("K"), 0),
        (vec![expired("X"), live("A"), live("B"), live("C")], None, 1),
    ] {
        let mut reads = LosesItsCursorUnderARead {
            index: ScriptedIndex {
                links,
                ties: 0,
                leaves: None,
                moves: None,
                newer: 0,
                newest_first: false,
                asked: Vec::new(),
                counted: 0,
            },
            under,
        };
        let (items, ended) = list_walk(&mut reads, after.map(str::to_string), 2)
            .await
            .unwrap();
        let listed: Vec<&str> = items.iter().map(|item| item.id.0.as_str()).collect();
        said.push((listed.join(" "), ended));
    }
    assert_eq!(said, [(String::new(), false), ("A".to_string(), false)]);
}

async fn walk_by_batches(
    index: &mut ScriptedIndex,
    mut after: Option<String>,
    limit: usize,
) -> Vec<String> {
    let mut items = Vec::new();
    let mut count = limit;
    let mut first = true;
    loop {
        let links = index.links(after.as_deref(), count, 0).await.unwrap();
        if !first && !links.behind_cursor {
            break;
        }
        let (ids, more) = cut(links, after.as_deref(), count);
        if ids.is_empty() {
            break;
        }
        let live = index.rows(&ids, &mut items, limit).await.unwrap();
        let owed = limit - items.len();
        let run_of_expired = !first && live == 0;
        let expired_tail =
            index.newest_first && live > 0 && items.last().map(|item| &item.id.0) != ids.last();
        if owed == 0 || !more || live == ids.len() || run_of_expired || expired_tail {
            break;
        }
        after = ids.into_iter().next_back();
        count = owed.max(EXPIRED_STRIDE);
        first = false;
    }
    items.into_iter().map(|item| item.id.0).collect()
}

#[tokio::test]
async fn a_list_read_ends_the_list_where_no_link_follows_in_every_layout() {
    const SEGMENTS: [usize; 5] = [0, 1, 31, 32, 33];
    let mut layouts = 0;
    for length in 0..=4_u32 {
        for layout in 0..SEGMENTS.len().pow(length) {
            let mut links: Vec<(String, bool)> = Vec::new();
            let mut rest = layout;
            for _ in 0..length {
                match SEGMENTS[rest % SEGMENTS.len()] {
                    0 => links.push((format!("L{}", links.len()), true)),
                    expired => {
                        for _ in 0..expired {
                            links.push((format!("X{}", links.len()), false));
                        }
                    }
                }
                rest /= SEGMENTS.len();
            }
            layouts += 1;
            let cursors: Vec<Option<usize>> = std::iter::once(None)
                .chain((0..links.len()).filter(|&at| links[at].1).map(Some))
                .collect();
            for newest_first in [false, true] {
                let mut index = ScriptedIndex {
                    links: links.clone(),
                    ties: 0,
                    leaves: None,
                    moves: None,
                    newer: 0,
                    newest_first,
                    asked: Vec::new(),
                    counted: 0,
                };
                for limit in 1..=3 {
                    for &cursor in &cursors {
                        let after = cursor.map(|at| links[at].0.clone());
                        let (items, ended) =
                            list_walk(&mut index, after.clone(), limit).await.unwrap();
                        let rows: Vec<String> = items.into_iter().map(|item| item.id.0).collect();
                        let case = (layout, length, newest_first, limit, cursor);
                        assert_eq!(
                            rows,
                            walk_by_batches(&mut index, after, limit).await,
                            "{case:?}"
                        );
                        let behind = rows
                            .last()
                            .and_then(|id| links.iter().position(|(link, _)| link == id))
                            .or(cursor)
                            .map_or(0, |at| at + 1);
                        assert_eq!(ended, behind == links.len(), "{case:?}: rows {rows:?}");
                    }
                }
            }
        }
    }
    assert_eq!(layouts, 781);
}

#[tokio::test]
async fn a_list_read_behind_a_cursor_late_among_tied_links_lists_the_rows_behind_it() {
    let live = |id: &str| (id.to_string(), true);
    let mut links: Vec<_> = (0..33).map(|i| live(&format!("S{i}"))).collect();
    links.extend([live("K"), live("A")]);
    let mut index = ScriptedIndex {
        links,
        ties: 33,
        leaves: None,
        moves: None,
        newer: 0,
        newest_first: false,
        asked: Vec::new(),
        counted: 0,
    };
    let (items, ended) = list_walk(&mut index, Some("K".to_string()), 1)
        .await
        .unwrap();
    let ids: Vec<&str> = items.iter().map(|item| item.id.0.as_str()).collect();
    assert_eq!(
        ids,
        ["A"],
        "the rows behind K; the read said ended={ended} and asked the index {:?}",
        index.asked
    );
}

#[tokio::test]
async fn a_list_read_reads_on_only_where_a_full_read_holds_no_link_behind_its_cursor() {
    let mut read_on = 0;
    for ties in 0..=110_usize {
        for behind in 0..=3_usize {
            let mut links: Vec<(String, bool)> =
                (0..ties).map(|i| (format!("S{i}"), true)).collect();
            links.push(("K".to_string(), true));
            links.extend((0..behind).map(|i| (format!("A{i}"), true)));
            for newest_first in [false, true] {
                for limit in 1..=3_usize {
                    let mut index = ScriptedIndex {
                        links: links.clone(),
                        ties,
                        leaves: None,
                        moves: None,
                        newer: 0,
                        newest_first,
                        asked: Vec::new(),
                        counted: 0,
                    };
                    let cursor = Some("K".to_string());
                    let (items, ended) =
                        list_walk(&mut index, cursor.clone(), limit).await.unwrap();
                    let rows: Vec<String> = items.into_iter().map(|item| item.id.0).collect();
                    let asked = std::mem::take(&mut index.asked);
                    let by_batches = walk_by_batches(&mut index, cursor, limit).await;
                    let case = (ties, behind, newest_first, limit);
                    let listed = behind.min(limit);
                    let expected: Vec<String> = (0..listed).map(|i| format!("A{i}")).collect();
                    assert_eq!(rows, expected, "{case:?}");
                    assert!(!ended || behind <= limit, "{case:?}");
                    if ties < limit + 31 {
                        let held = limit + 31 - ties;
                        if held >= limit || behind < held {
                            assert_eq!(rows, by_batches, "{case:?}");
                            assert_eq!((asked, index.counted), (vec![limit], 0), "{case:?}");
                        } else {
                            assert_eq!(by_batches, expected[..held], "{case:?}");
                            assert_eq!(
                                (asked, index.counted),
                                (vec![limit, EXPIRED_STRIDE], 0),
                                "{case:?}"
                            );
                            assert_eq!(ended, behind <= limit, "{case:?}");
                        }
                        continue;
                    }
                    read_on += 1;
                    assert_eq!(by_batches, Vec::<String>::new(), "{case:?}");
                    let further = ties / (limit + 31);
                    let held = limit + 31 - (ties - further * (limit + 31));
                    if held >= limit || behind < held {
                        assert_eq!((asked, index.counted), (vec![limit; 2], 1), "{case:?}");
                        assert_eq!(ended, listed == behind && behind < held, "{case:?}");
                    } else {
                        assert_eq!(asked[..2], vec![limit; 2], "{case:?}");
                        assert!(asked.len() > 2, "{case:?}");
                        assert!(
                            asked[2..].iter().all(|&count| count == EXPIRED_STRIDE),
                            "{case:?}"
                        );
                    }
                }
            }
        }
    }
    assert_eq!(read_on, 1872);
}

#[tokio::test]
async fn a_list_read_reads_on_no_further_than_the_links_that_share_its_cursors_score() {
    let live = |id: String| (id, true);
    let mut links: Vec<_> = (0..32).map(|i| live(format!("S{i}"))).collect();
    links.push(live("K".to_string()));
    links.extend((0..200).map(|i| live(format!("A{i}"))));
    let mut index = ScriptedIndex {
        links,
        ties: 32,
        leaves: Some("S0"),
        moves: None,
        newer: 0,
        newest_first: false,
        asked: Vec::new(),
        counted: 0,
    };
    let (items, ended) = list_walk(&mut index, Some("K".to_string()), 1)
        .await
        .unwrap();
    assert_eq!((items.len(), ended), (0, false));
    assert_eq!((index.asked, index.counted), (vec![1, 1], 1));
}

#[tokio::test]
async fn a_list_read_that_loses_its_cursor_while_reading_on_does_not_end_the_list() {
    for leaves in ["S0", "K"] {
        let mut links: Vec<_> = (0..32).map(|i| (format!("S{i}"), true)).collect();
        links.extend([("K".to_string(), true), ("A".to_string(), true)]);
        let mut index = ScriptedIndex {
            links,
            ties: 32,
            leaves: Some(leaves),
            moves: None,
            newer: 0,
            newest_first: false,
            asked: Vec::new(),
            counted: 0,
        };
        let (items, ended) = list_walk(&mut index, Some("K".to_string()), 1)
            .await
            .unwrap();
        assert_eq!((items.len(), ended), (0, false), "{leaves} leaves");
        assert_eq!(
            (index.asked, index.counted),
            (vec![1, 1], 1),
            "{leaves} leaves"
        );
    }
}

#[tokio::test]
async fn a_list_read_reads_on_behind_its_own_cursor_too() {
    let mut links: Vec<_> = (0..64).map(|i| (format!("S{i}"), true)).collect();
    links.extend([
        ("K".to_string(), true),
        ("E".to_string(), false),
        ("A".to_string(), true),
    ]);
    let mut index = ScriptedIndex {
        links,
        ties: 64,
        leaves: None,
        moves: None,
        newer: 0,
        newest_first: false,
        asked: Vec::new(),
        counted: 0,
    };
    let (items, ended) = list_walk(&mut index, Some("K".to_string()), 1)
        .await
        .unwrap();
    let ids: Vec<&str> = items.iter().map(|item| item.id.0.as_str()).collect();
    assert_eq!((ids, ended), (vec!["A"], true));
    assert_eq!((index.asked, index.counted), (vec![1, 1, 32, 32], 2));
}

async fn read_on_by_every_step(
    reads: &mut ScriptedIndex,
    links: Links,
    cursor: &str,
    count: usize,
) -> Links {
    if !holds_none_behind(&links, cursor) {
        return links;
    }
    let tied = reads.tied(cursor).await.unwrap().links;
    let mut skip = links.ids.len().saturating_sub(1);
    while skip < tied {
        let on = reads.links(Some(cursor), count, skip).await.unwrap();
        if !holds_none_behind(&on, cursor) {
            let holds_cursor = on.ids.iter().any(|id| id == cursor);
            return if holds_cursor { on } else { links };
        }
        skip += on.ids.len().saturating_sub(1).max(1);
    }
    links
}

#[tokio::test]
async fn a_read_on_holds_what_a_walk_of_every_step_ends_on() {
    let index = |ties: usize, behind: usize| {
        let mut links: Vec<(String, bool)> = (0..ties).map(|i| (format!("S{i}"), true)).collect();
        links.push(("K".to_string(), true));
        links.extend((0..behind).map(|i| (format!("A{i}"), true)));
        ScriptedIndex {
            links,
            ties,
            leaves: None,
            moves: None,
            newer: 0,
            newest_first: false,
            asked: Vec::new(),
            counted: 0,
        }
    };
    let mut walked_many_steps = 0;
    for ties in 0..=420_usize {
        for behind in [0_usize, 1, 7, 40] {
            for count in [1_usize, 2, 20] {
                let case = (ties, behind, count);
                let mut by_place = index(ties, behind);
                let first = by_place.links(Some("K"), count, 0).await.unwrap();
                let on = read_on_to_cursor(&mut by_place, first, "K", count)
                    .await
                    .unwrap();
                let mut by_steps = index(ties, behind);
                let first = by_steps.links(Some("K"), count, 0).await.unwrap();
                let stepped = read_on_by_every_step(&mut by_steps, first, "K", count).await;
                assert_eq!(
                    (&on.ids, on.full, on.behind_cursor),
                    (&stepped.ids, stepped.full, stepped.behind_cursor),
                    "{case:?}"
                );
                assert!(by_place.asked.len() <= 2, "{case:?}");
                assert_eq!(by_place.counted, by_steps.counted, "{case:?}");
                if by_steps.asked.len() > 2 {
                    walked_many_steps += 1;
                }
            }
        }
    }
    assert!(walked_many_steps > 3_000, "{walked_many_steps}");
}

#[tokio::test]
async fn a_page_behind_a_cursor_deep_among_tied_links_asks_one_further_read() {
    let mut links: Vec<(String, bool)> = (0..3_376).map(|i| (format!("S{i}"), true)).collect();
    links.push(("K".to_string(), true));
    links.extend((0..200).map(|i| (format!("A{i}"), true)));
    let mut index = ScriptedIndex {
        links,
        ties: 3_376,
        leaves: None,
        moves: None,
        newer: 0,
        newest_first: false,
        asked: Vec::new(),
        counted: 0,
    };
    let (items, ended) = list_walk(&mut index, Some("K".to_string()), 20)
        .await
        .unwrap();
    let rows: Vec<&str> = items.iter().map(|item| item.id.0.as_str()).collect();
    let expected: Vec<String> = (0..20).map(|i| format!("A{i}")).collect();
    assert_eq!(rows, expected);
    assert!(!ended);
    assert_eq!((index.asked, index.counted), (vec![20, 20], 1));
}

#[tokio::test]
async fn a_read_on_whose_cursor_left_its_step_takes_every_step_from_the_first() {
    let mut links: Vec<_> = (0..64).map(|i| (format!("S{i}"), true)).collect();
    links.push(("K".to_string(), true));
    links.extend((0..3).map(|i| (format!("A{i}"), true)));
    let mut index = ScriptedIndex {
        links,
        ties: 64,
        leaves: Some("S0"),
        moves: None,
        newer: 0,
        newest_first: false,
        asked: Vec::new(),
        counted: 0,
    };
    let (items, ended) = list_walk(&mut index, Some("K".to_string()), 1)
        .await
        .unwrap();
    let rows: Vec<&str> = items.iter().map(|item| item.id.0.as_str()).collect();
    assert_eq!((rows, ended), (vec!["A0"], false));
    assert_eq!((index.asked, index.counted), (vec![1, 1, 1], 1));
}

struct TellsAPlacePastTheLinks {
    index: ScriptedIndex,
    links: Option<usize>,
}

impl LinkReads for TellsAPlacePastTheLinks {
    fn newest_first(&self) -> bool {
        self.index.newest_first()
    }

    async fn links(
        &mut self,
        after: Option<&str>,
        count: usize,
        skip: usize,
    ) -> ConversationItemResult<Links> {
        self.index.links(after, count, skip).await
    }

    async fn tied(&mut self, after: &str) -> ConversationItemResult<Tied> {
        let tied = self.index.tied(after).await?;
        let links = self.links.unwrap_or(tied.links);
        Ok(Tied {
            before: tied.before + links,
            links,
        })
    }

    async fn rows(
        &mut self,
        ids: &[String],
        items: &mut Vec<ConversationItem>,
        limit: usize,
    ) -> ConversationItemResult<usize> {
        self.index.rows(ids, items, limit).await
    }
}

fn a_cursor_behind_64_tied_links(links: Option<usize>) -> TellsAPlacePastTheLinks {
    let mut tied: Vec<_> = (0..64).map(|i| (format!("S{i}"), true)).collect();
    tied.push(("K".to_string(), true));
    tied.extend((0..3).map(|i| (format!("A{i}"), true)));
    TellsAPlacePastTheLinks {
        index: ScriptedIndex {
            links: tied,
            ties: 64,
            leaves: None,
            moves: None,
            newer: 0,
            newest_first: false,
            asked: Vec::new(),
            counted: 0,
        },
        links,
    }
}

#[tokio::test]
async fn a_place_past_the_links_of_the_score_asks_no_read_of_its_own() {
    let mut index = a_cursor_behind_64_tied_links(None);
    let (items, ended) = list_walk(&mut index, Some("K".to_string()), 1)
        .await
        .unwrap();
    let rows: Vec<&str> = items.iter().map(|item| item.id.0.as_str()).collect();
    assert_eq!((rows, ended), (vec!["A0"], false));
    assert_eq!((index.index.asked, index.index.counted), (vec![1, 1, 1], 1));
}

#[tokio::test]
async fn a_place_past_links_that_fill_no_step_is_still_read() {
    let mut index = a_cursor_behind_64_tied_links(Some(8));
    let (items, ended) = list_walk(&mut index, Some("K".to_string()), 1)
        .await
        .unwrap();
    let rows: Vec<&str> = items.iter().map(|item| item.id.0.as_str()).collect();
    assert_eq!((rows, ended), (vec!["A0"], false));
    assert_eq!((index.index.asked, index.index.counted), (vec![1, 1], 1));
}

#[tokio::test]
async fn a_place_past_links_that_fill_one_step_asks_no_read_of_its_own() {
    let mut index = a_cursor_behind_64_tied_links(Some(32));
    let (items, ended) = list_walk(&mut index, Some("K".to_string()), 1)
        .await
        .unwrap();
    let rows: Vec<&str> = items.iter().map(|item| item.id.0.as_str()).collect();
    assert_eq!((rows, ended), (Vec::<&str>::new(), false));
    assert_eq!((index.index.asked, index.index.counted), (vec![1], 1));
}

#[tokio::test]
#[ignore = "requires a live Redis server; set DATA_CONNECTOR_TEST_REDIS_URL and run with -- --ignored"]
async fn the_index_tells_the_place_of_a_cursor_among_the_links_of_its_score_in_both_orders() {
    let Ok(url) = std::env::var("DATA_CONNECTOR_TEST_REDIS_URL") else {
        return;
    };
    let storage = RedisConversationItemStorage::new(
        RedisStore::new(RedisConfig {
            url,
            pool_max: 1,
            op_timeout_secs: 5,
            schema: None,
            retention_days: None,
        })
        .expect("a pool is built without a connection"),
    );

    let run = StoredResponse::new(None).id.0;
    let mut reads = IndexReads {
        storage: &storage,
        conn: storage.conn().await.expect("connect"),
        key: storage.conv_items_key(&format!("conv_place_{run}")),
        order: SortOrder::Asc,
    };
    let mut layout = redis::pipe();
    layout.zadd(&reads.key, "early", 1);
    for id in ["t0", "t1", "t2", "t3", "t4"] {
        layout.zadd(&reads.key, id, 2);
    }
    layout.zadd(&reads.key, "late", 3);
    layout
        .query_async::<()>(&mut reads.conn)
        .await
        .expect("the layout");

    for (order, tied_in_order) in [
        (SortOrder::Asc, ["t0", "t1", "t2", "t3", "t4"]),
        (SortOrder::Desc, ["t4", "t3", "t2", "t1", "t0"]),
    ] {
        reads.order = order;
        for (before, cursor) in tied_in_order.into_iter().enumerate() {
            let tied = reads.tied(cursor).await.expect("the place");
            assert_eq!((tied.links, tied.before), (5, before), "{order:?} {cursor}");
            let on = reads
                .links(Some(cursor), 1, tied.before)
                .await
                .expect("the read at the place");
            assert_eq!(
                on.ids.first().map(String::as_str),
                Some(cursor),
                "{order:?} {cursor}"
            );
        }
        let gone = reads.tied("gone").await.expect("no place");
        assert_eq!((gone.links, gone.before), (0, 0), "{order:?}");
    }

    let key = reads.key.clone();
    reads
        .conn
        .del::<_, ()>(&key)
        .await
        .expect("the index of this run leaves");
}

#[tokio::test]
#[ignore = "requires a live Redis server; set DATA_CONNECTOR_TEST_REDIS_URL and run with -- --ignored"]
async fn a_lookup_by_an_output_item_holds_one_connection_at_a_time() {
    let Ok(url) = std::env::var("DATA_CONNECTOR_TEST_REDIS_URL") else {
        return;
    };
    let storage = RedisResponseStorage::new(
        RedisStore::new(RedisConfig {
            url,
            pool_max: 1,
            op_timeout_secs: 5,
            schema: None,
            retention_days: None,
        })
        .expect("a pool is built without a connection"),
    );

    let mut response = StoredResponse::new(None);
    let item = format!("msg_{}", response.id.0);
    response.raw_response = json!({"output": [{"type": "message", "id": item}]});
    storage
        .store_response(response.clone())
        .await
        .expect("the record is stored");

    let found = storage
        .find_response_by_output_item(&item)
        .await
        .expect("the lookup answers from a pool of one");
    assert_eq!(found.map(|stored| stored.id.0), Some(response.id.0.clone()));

    storage
        .delete_response(&response.id)
        .await
        .expect("the record of this run leaves");
}

#[tokio::test]
async fn a_page_behind_a_cursor_that_shares_its_score_lists_its_count_while_rows_follow() {
    let live = |id: &str| (id.to_string(), true);
    let mut links: Vec<_> = (0..32).map(|i| live(&format!("S{i}"))).collect();
    links.extend([live("K"), live("A"), live("B"), live("C")]);
    let mut index = ScriptedIndex {
        links,
        ties: 32,
        leaves: None,
        moves: None,
        newer: 0,
        newest_first: false,
        asked: Vec::new(),
        counted: 0,
    };
    let (items, ended) = list_walk(&mut index, Some("K".to_string()), 2)
        .await
        .unwrap();
    let ids: Vec<&str> = items.iter().map(|item| item.id.0.as_str()).collect();
    assert_eq!(
        (ids.join(" "), ended),
        ("A B".to_string(), false),
        "two rows follow the cursor and a third follows them"
    );
    assert_eq!((index.asked, index.counted), (vec![2, 32], 0));
}

#[tokio::test]
async fn a_walk_by_pages_lists_every_row_where_links_share_a_score() {
    let mut walks = 0;
    for total in 0..=72_usize {
        for ties in [0, 1, 31, 32, 33, 34, 35, 64, usize::MAX] {
            for limit in 1..=3_usize {
                let mut index = ScriptedIndex {
                    links: (0..total).map(|i| (format!("L{i}"), true)).collect(),
                    ties,
                    leaves: None,
                    moves: None,
                    newer: 0,
                    newest_first: false,
                    asked: Vec::new(),
                    counted: 0,
                };
                let mut listed: Vec<String> = Vec::new();
                let mut after: Option<String> = None;
                loop {
                    let (items, ended) = list_walk(&mut index, after.clone(), limit).await.unwrap();
                    let full = items.len() == limit;
                    listed.extend(items.into_iter().map(|item| item.id.0));
                    if !full || ended || listed.len() > total {
                        break;
                    }
                    after = listed.last().cloned();
                }
                let rows: Vec<String> = index.links.into_iter().map(|(id, _)| id).collect();
                assert_eq!(
                    listed, rows,
                    "{total} links, {ties} of a score before a cursor, pages of {limit}"
                );
                walks += 1;
            }
        }
    }
    assert_eq!(walks, 73 * 9 * 3);
}

#[derive(Default)]
struct FakeRedisState {
    hashes: HashMap<String, String>,
    pttls: HashMap<String, i64>,
    scripts: HashMap<String, String>,
    commands: Vec<(String, String, i64)>,
    hold_item_evalshas_until: usize,
    drop_after_evalsha: Option<usize>,
    script_loads: usize,
    expires_applied: usize,
    fail_scripts: bool,
    fail_load: bool,
    fail_key: Option<String>,
    fail_key_once: Option<(String, String)>,
    fail_key_after_load: Option<(String, String)>,
    refuse: Vec<&'static str>,
}

impl FakeRedisState {
    fn put_response(&mut self, id: &str, raw: &Value, pttl: i64) {
        self.hashes
            .insert(format!("response:{id}"), raw.to_string());
        self.pttls.insert(format!("response:{id}"), pttl);
        for item_id in output_item_ids(raw) {
            self.pttls.insert(format!("output_item:{item_id}"), pttl);
        }
    }

    fn run_script(&mut self, script: &str, key: &str, arg: i64) -> i64 {
        assert!(
            script.contains("redis.call('PTTL', KEYS[1])")
                && script.contains("tonumber(ARGV[1])")
                && script.contains("pttl == -1 or (pttl > 0 and ms < pttl)")
                && script.contains("redis.call('PEXPIRE', KEYS[1], ARGV[1])")
                && script.matches("redis.call(").count() == 2
                && script.matches("'PEXPIRE'").count() == 1
                && script.matches("'EXPIRE'").count() == 0
                && !script.contains("KEYS[2]"),
            "unexpected expiry script: {script}"
        );
        let pttl = self.pttls.get(key).copied().unwrap_or(-2);
        if pttl == -1 || (pttl > 0 && arg < pttl) {
            self.pttls.insert(key.to_string(), arg);
            self.expires_applied += 1;
            1
        } else {
            0
        }
    }

    fn refuses(&self, commands: &[&str]) -> bool {
        commands.iter().any(|command| self.refuse.contains(command))
    }

    /// `STORE_IF_OPEN` without its tenant check and identifier entry, then the expiry of
    /// `CLOSE_UNSTORED`. The tests of the script texts hold the order of the commands.
    fn run_store_if_open(
        &mut self,
        closes_unstored: bool,
        keys: &[String],
        argv: &[String],
    ) -> &str {
        const REFUSED: &str = "-NOPERM this user has no permissions to run the command";
        let Some(raw) = self.hashes.get(&keys[0]) else {
            return "+missing";
        };
        let raw: Value = serde_json::from_str(raw).unwrap();
        let status = raw["status"].as_str().unwrap_or("");
        if TERMINAL_RESPONSE_STATUSES.contains(&status) {
            return "+closed";
        }
        if self.refuses(&["HSET"]) {
            return REFUSED;
        }
        self.hashes.insert(keys[0].clone(), argv[7].clone());
        let seconds = argv[4].parse::<i64>().ok();
        if keys.len() > 1 && self.refuses(&[if seconds.is_some() { "SETEX" } else { "SET" }]) {
            return REFUSED;
        }
        let pttl = seconds.map_or(-1, |seconds| seconds * 1000);
        self.pttls
            .extend(keys[1..].iter().map(|key| (key.clone(), pttl)));
        if seconds.is_some() {
            if self.refuses(&["EXPIRE"]) {
                return REFUSED;
            }
            self.pttls.insert(keys[0].clone(), pttl);
        }
        if closes_unstored && !self.refuses(&["PTTL", "PEXPIRE"]) {
            for key in keys {
                self.run_script(EXPIRE_IF_EARLIER_SCRIPT, key, 600_000);
            }
        }
        "+stored"
    }
}

async fn read_resp_array<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
) -> Option<Vec<String>> {
    use tokio::io::{AsyncBufReadExt, AsyncReadExt};

    let mut line = String::new();
    if reader.read_line(&mut line).await.ok()? == 0 {
        return None;
    }
    let count: usize = line.trim().strip_prefix('*')?.parse().ok()?;
    let mut parts = Vec::with_capacity(count);
    for _ in 0..count {
        line.clear();
        if reader.read_line(&mut line).await.ok()? == 0 {
            return None;
        }
        let len: usize = line.trim().strip_prefix('$')?.parse().ok()?;
        let mut buf = vec![0u8; len + 2];
        reader.read_exact(&mut buf).await.ok()?;
        parts.push(String::from_utf8_lossy(&buf[..len]).into_owned());
    }
    Some(parts)
}

async fn spawn_fake_redis() -> (String, Arc<parking_lot::Mutex<FakeRedisState>>) {
    use tokio::io::AsyncWriteExt;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let state = Arc::new(parking_lot::Mutex::new(FakeRedisState::default()));
    let server_state = Arc::clone(&state);
    #[expect(
        clippy::disallowed_methods,
        reason = "in-process loopback test server exits when the test runtime drops"
    )]
    tokio::spawn(async move {
        while let Ok((socket, _)) = listener.accept().await {
            let conn_state = Arc::clone(&server_state);
            #[expect(
                clippy::disallowed_methods,
                reason = "in-process loopback test connection exits when client drops"
            )]
            tokio::spawn(async move {
                let (read_half, mut write_half) = socket.into_split();
                let mut reader = tokio::io::BufReader::new(read_half);
                let mut held_replies: Vec<String> = Vec::new();
                let mut evalshas_seen: usize = 0;
                while let Some(args) = read_resp_array(&mut reader).await {
                    let cmd = args[0].to_ascii_uppercase();
                    let reply = match cmd.as_str() {
                        "CLIENT" => "+OK\r\n".to_string(),
                        "PING" => "+PONG\r\n".to_string(),
                        "HSET" => ":1\r\n".to_string(),
                        "HGET" if args[2] == "safety_identifier" => "$3\r\nsid\r\n".to_string(),
                        "HGETALL" => {
                            let raw = conn_state.lock().hashes[&args[1]].clone();
                            let fields =
                                ["created_at", "2026-01-01T00:00:00Z", "raw_response", &raw];
                            let mut reply = format!("*{}\r\n", fields.len());
                            for field in fields {
                                reply.push_str(&format!("${}\r\n{field}\r\n", field.len()));
                            }
                            reply
                        }
                        "HGET" => {
                            let guard = conn_state.lock();
                            match guard.hashes.get(&args[1]) {
                                Some(v) => format!("${}\r\n{v}\r\n", v.len()),
                                None => "$-1\r\n".to_string(),
                            }
                        }
                        "EXPIRE" => {
                            let secs: i64 = args[2].parse().unwrap();
                            let mut guard = conn_state.lock();
                            guard
                                .commands
                                .push(("EXPIRE".into(), args[1].clone(), secs));
                            if guard.pttls.contains_key(&args[1]) {
                                guard
                                    .pttls
                                    .insert(args[1].clone(), secs.saturating_mul(1000));
                                guard.expires_applied += 1;
                                ":1\r\n".to_string()
                            } else {
                                ":0\r\n".to_string()
                            }
                        }
                        "EVALSHA" => {
                            let mut guard = conn_state.lock();
                            if guard
                                .fail_key_once
                                .as_ref()
                                .is_some_and(|(k, _)| k == &args[3])
                            {
                                let (_, err) = guard.fail_key_once.take().unwrap();
                                format!("-{err}\r\n")
                            } else if guard.script_loads > 0
                                && guard
                                    .fail_key_after_load
                                    .as_ref()
                                    .is_some_and(|(k, _)| k == &args[3])
                            {
                                let err = guard.fail_key_after_load.as_ref().unwrap().1.clone();
                                format!("-{err}\r\n")
                            } else if guard.fail_scripts
                                || guard.fail_key.as_deref() == Some(args[3].as_str())
                            {
                                "-ERR script failed\r\n".to_string()
                            } else if [STORE_IF_OPEN.get_hash(), CLOSE_UNSTORED.get_hash()]
                                .contains(&args[1].as_str())
                            {
                                let closes_unstored = args[1] == CLOSE_UNSTORED.get_hash();
                                let (keys, argv) =
                                    args[3..].split_at(args[2].parse::<usize>().unwrap());
                                let answer = guard.run_store_if_open(closes_unstored, keys, argv);
                                format!("{answer}\r\n")
                            } else if guard.refuses(&["PTTL", "PEXPIRE"]) {
                                "-NOPERM this user has no permissions to run the command\r\n"
                                    .to_string()
                            } else if args[2] != "1" {
                                "-ERR CROSSSLOT multi-key script\r\n".to_string()
                            } else if let Some(script) = guard.scripts.get(&args[1]).cloned() {
                                let arg: i64 = args[4].parse().unwrap();
                                guard
                                    .commands
                                    .push(("EVALSHA".into(), args[3].clone(), arg));
                                let changed = guard.run_script(&script, &args[3], arg);
                                format!(":{changed}\r\n")
                            } else {
                                "-NOSCRIPT No matching script. Please use EVAL.\r\n".to_string()
                            }
                        }
                        "SCRIPT"
                            if args
                                .get(1)
                                .is_some_and(|sub| sub.eq_ignore_ascii_case("LOAD")) =>
                        {
                            let mut guard = conn_state.lock();
                            if guard.fail_scripts || guard.fail_load {
                                "-ERR load failed\r\n".to_string()
                            } else {
                                let sha = redis::Script::new(&args[2]).get_hash().to_string();
                                guard.scripts.insert(sha.clone(), args[2].clone());
                                guard.script_loads += 1;
                                format!("${}\r\n{sha}\r\n", sha.len())
                            }
                        }
                        "EVAL" => {
                            let mut guard = conn_state.lock();
                            if guard.fail_scripts {
                                "-ERR script failed\r\n".to_string()
                            } else if args[2] != "1" {
                                "-ERR CROSSSLOT multi-key script\r\n".to_string()
                            } else {
                                let sha = redis::Script::new(&args[1]).get_hash().to_string();
                                guard.scripts.insert(sha, args[1].clone());
                                let arg: i64 = args[4].parse().unwrap();
                                guard.commands.push(("EVAL".into(), args[3].clone(), arg));
                                let changed = guard.run_script(&args[1], &args[3], arg);
                                format!(":{changed}\r\n")
                            }
                        }
                        other => format!("-ERR unknown command {other}\r\n"),
                    };
                    if cmd == "EVALSHA" {
                        evalshas_seen += 1;
                        if conn_state
                            .lock()
                            .drop_after_evalsha
                            .is_some_and(|limit| evalshas_seen >= limit)
                        {
                            break;
                        }
                    }
                    let hold = conn_state.lock().hold_item_evalshas_until;
                    if cmd == "EVALSHA"
                        && hold > 1
                        && args.get(3).is_some_and(|k| k.starts_with("output_item:"))
                    {
                        held_replies.push(reply);
                        if held_replies.len() < hold {
                            continue;
                        }
                        for held in held_replies.drain(..) {
                            if write_half.write_all(held.as_bytes()).await.is_err() {
                                return;
                            }
                        }
                    } else if write_half.write_all(reply.as_bytes()).await.is_err() {
                        break;
                    }
                }
            });
        }
    });
    (format!("redis://{addr}"), state)
}

fn fake_redis_storage(url: String) -> RedisResponseStorage {
    fake_redis_storage_keeping(url, Some(30))
}

fn fake_redis_storage_keeping(url: String, retention_days: Option<u64>) -> RedisResponseStorage {
    RedisResponseStorage::new(
        RedisStore::new(RedisConfig {
            url,
            pool_max: 2,
            op_timeout_secs: 5,
            schema: None,
            retention_days,
        })
        .expect("pool builds without connecting"),
    )
}

#[tokio::test]
async fn a_closing_write_of_an_unstored_record_sets_its_window_though_its_answer_is_lost() {
    for (retention_days, refuse) in [
        (Some(30), vec![]),
        (None, vec![]),
        (None, vec!["EXPIRE", "SETEX"]),
    ] {
        let case = format!("retention {retention_days:?}, {refuse:?} refused");
        let (url, state) = spawn_fake_redis().await;
        let storage = fake_redis_storage_keeping(url, retention_days);
        let id = ResponseId::from("resp_1");
        let open = json!({"status": "in_progress", "store": false, "output": []});
        let standing = retention_days.map_or(-1, |_| 2_592_000_000);
        state.lock().put_response("resp_1", &open, standing);
        state.lock().refuse = refuse;
        state.lock().drop_after_evalsha = Some(1);

        let closed = json!({"status": "completed", "store": false,
            "output": [{"id": "rs_1"}, {"id": "msg_1"}]});
        let lost = storage.update_response_object_if_open(&id, closed).await;
        assert!(
            matches!(lost, Err(ResponseStorageError::Unavailable(_))),
            "{case}: the answer went with the connection: {lost:?}"
        );
        let keys = ["response:resp_1", "output_item:rs_1", "output_item:msg_1"];
        for key in keys {
            assert_eq!(state.lock().pttls[key], 600_000, "{case}: {key}");
        }

        state.lock().drop_after_evalsha = None;
        for key in keys {
            state.lock().pttls.insert(key.into(), 300_000);
        }
        let cancelled = json!({"status": "cancelled", "store": false, "output": []});
        let second = storage.update_response_object_if_open(&id, cancelled).await;
        assert!(
            matches!(&second, Ok(ConditionalStore::Closed(current)) if current.raw_response["status"] == "completed"),
            "{case}: the record was closed already: {second:?}"
        );
        storage
            .expire_response(&id, Duration::from_secs(600))
            .await
            .unwrap();
        for key in keys {
            let left = state.lock().pttls[key];
            assert_eq!(left, 300_000, "{case}: {key}: neither call moves it later");
        }
    }
}

/// `store: true` runs `STORE_IF_OPEN` alone, so it shows how a refused command ends without the
/// expiry in the same run.
#[tokio::test]
async fn a_refused_command_ends_an_unstored_close_as_it_ends_any_other_write() {
    const KEYS: [&str; 3] = ["response:resp_1", "output_item:rs_1", "output_item:msg_1"];
    const DAYS: Option<u64> = Some(30);
    const KEPT: Option<i64> = Some(2_000_000_000);
    const FULL: Option<i64> = Some(2_592_000_000);
    const WINDOW: Option<i64> = Some(600_000);
    const OFF: Option<i64> = Some(-1);
    // What refuses the command, the status, and what is left of the record and of the item keys.
    for (retention_days, denied, refused_by, status, record_left, items_left) in [
        (DAYS, "HSET", "write", "in_progress", KEPT, None),
        (DAYS, "SETEX", "write", "completed", KEPT, None),
        (DAYS, "SET", "nothing", "completed", WINDOW, WINDOW),
        (DAYS, "EXPIRE", "write", "completed", KEPT, FULL),
        (DAYS, "PTTL", "second call", "completed", FULL, FULL),
        (DAYS, "PEXPIRE", "second call", "completed", FULL, FULL),
        (None, "HSET", "write", "in_progress", OFF, None),
        (None, "SETEX", "nothing", "completed", WINDOW, WINDOW),
        (None, "SET", "write", "completed", OFF, None),
        (None, "EXPIRE", "nothing", "completed", WINDOW, WINDOW),
        (None, "PTTL", "second call", "completed", OFF, OFF),
        (None, "PEXPIRE", "second call", "completed", OFF, OFF),
    ] {
        for store in [true, false] {
            let case = format!("store {store}, retention {retention_days:?}, {denied} denied");
            let (url, state) = spawn_fake_redis().await;
            let storage = fake_redis_storage_keeping(url, retention_days);
            let id = ResponseId::from("resp_1");
            let open = json!({"status": "in_progress", "store": store, "output": []});
            let standing = if retention_days.is_some() { KEPT } else { OFF };
            state
                .lock()
                .put_response("resp_1", &open, standing.unwrap());
            state.lock().refuse = vec![denied];
            let refused = |answer: String| answer.contains("NoPerm");
            let left = || KEYS.map(|key| state.lock().pttls.get(key).copied());

            let closed = json!({"status": "completed", "store": store,
                "output": [{"id": "rs_1"}, {"id": "msg_1"}]});
            let answer = storage.update_response_object_if_open(&id, closed).await;
            if refused_by == "write" {
                assert!(answer.is_err(), "{case}: {answer:?}");
                assert!(refused(format!("{answer:?}")), "{case}: {answer:?}");
            } else {
                assert!(
                    matches!(answer, Ok(ConditionalStore::Stored)),
                    "{case}: {answer:?}"
                );
            }
            let object: Value = serde_json::from_str(&state.lock().hashes[KEYS[0]]).unwrap();
            assert_eq!(object["status"], status, "{case}");
            let end = [record_left, items_left, items_left];
            let after_write = if store && refused_by == "nothing" {
                [if retention_days.is_some() { FULL } else { OFF }; 3]
            } else {
                end
            };
            assert_eq!(left(), after_write, "{case}: after the write");

            if refused_by != "write" {
                let window = Duration::from_secs(600);
                let second = storage.expire_response(&id, window).await;
                if refused_by == "second call" {
                    assert!(second.is_err(), "{case}: {second:?}");
                    assert!(refused(format!("{second:?}")), "{case}: {second:?}");
                } else {
                    assert!(second.is_ok(), "{case}: {second:?}");
                }
                assert_eq!(left(), end, "{case}: after the second call");
            }
        }
    }
}

#[tokio::test]
async fn only_a_closing_write_of_an_unstored_record_gives_less_than_the_retention() {
    for (written, kept) in [
        (json!({"status": "in_progress", "store": false}), 2_592_000),
        (json!({"status": "expired", "store": false}), 2_592_000),
        (json!({"store": false}), 2_592_000),
        (json!({"status": "completed", "store": true}), 2_592_000),
        (json!({"status": "completed"}), 2_592_000),
        (json!({"status": "completed", "store": "false"}), 2_592_000),
        (json!({"status": "completed", "store": false}), 600),
        (json!({"status": "incomplete", "store": false}), 600),
        (json!({"status": "failed", "store": false}), 600),
        (json!({"status": "cancelled", "store": false}), 600),
    ] {
        let (url, state) = spawn_fake_redis().await;
        let storage = fake_redis_storage(url);
        let open = json!({"status": "queued"});
        state.lock().put_response("resp_1", &open, 1_000);
        let stored = storage
            .update_response_object_if_open(&ResponseId::from("resp_1"), written.clone())
            .await;
        assert!(matches!(stored, Ok(ConditionalStore::Stored)), "{stored:?}");
        let guard = state.lock();
        assert_eq!(guard.pttls["response:resp_1"], kept * 1000, "{written}");
        assert_eq!(
            guard.commands,
            [("EXPIRE".into(), "safety:sid:responses".into(), 2_592_000)],
            "the identifier index keeps the retention: {written}"
        );
    }
}

#[tokio::test]
async fn expire_response_tightens_missing_or_longer_ttl_and_never_extends() {
    let (url, state) = spawn_fake_redis().await;
    let storage = fake_redis_storage(url);

    let raw_ret = json!({
        "id": "resp_ret",
        "output": [{"id": "rs_2"}, {"id": "msg_2"}]
    });
    state
        .lock()
        .put_response("resp_ret", &raw_ret, 2_592_000_000);
    for (after, expected, applied_delta) in [
        (Duration::from_secs(600), 600_000, 3),
        (Duration::from_secs(300), 300_000, 3),
        (Duration::from_secs(300), 300_000, 0),
        (Duration::from_secs(600), 300_000, 0),
        (Duration::MAX, 300_000, 0),
    ] {
        let before = state.lock().expires_applied;
        storage
            .expire_response(&ResponseId::from("resp_ret"), after)
            .await
            .unwrap();
        let guard = state.lock();
        assert_eq!(
            guard.expires_applied - before,
            applied_delta,
            "applied count after {after:?}"
        );
        for key in ["output_item:rs_2", "output_item:msg_2", "response:resp_ret"] {
            assert_eq!(
                guard.pttls.get(key),
                Some(&expected),
                "{key} after {after:?}"
            );
        }
    }
    assert_eq!(state.lock().script_loads, 1);
    assert_eq!(
        state.lock().commands[..3],
        [
            ("EVALSHA".into(), "output_item:rs_2".into(), 600_000),
            ("EVALSHA".into(), "output_item:msg_2".into(), 600_000),
            ("EVALSHA".into(), "response:resp_ret".into(), 600_000),
        ]
    );

    let before = state.lock().expires_applied;
    storage
        .expire_response(&ResponseId::from("resp_missing"), Duration::from_secs(600))
        .await
        .unwrap();
    assert!(!state.lock().pttls.contains_key("response:resp_missing"));
    assert_eq!(state.lock().expires_applied, before);

    let raw_persist = json!({
        "id": "resp_persist",
        "output": [{"id": "rs_1"}, {"id": "msg_1"}]
    });
    state.lock().put_response("resp_persist", &raw_persist, -1);
    let before = state.lock().expires_applied;
    storage
        .expire_response(&ResponseId::from("resp_persist"), Duration::from_secs(600))
        .await
        .unwrap();
    assert_eq!(state.lock().expires_applied - before, 3);
    for key in [
        "output_item:rs_1",
        "output_item:msg_1",
        "response:resp_persist",
    ] {
        assert_eq!(state.lock().pttls.get(key), Some(&600_000), "{key}");
    }

    state
        .lock()
        .put_response("resp_imminent", &json!({"id": "resp_imminent"}), 0);
    let before = state.lock().expires_applied;
    storage
        .expire_response(&ResponseId::from("resp_imminent"), Duration::ZERO)
        .await
        .unwrap();
    assert_eq!(state.lock().pttls.get("response:resp_imminent"), Some(&0));
    assert_eq!(state.lock().expires_applied, before);
}

#[tokio::test]
async fn expire_response_tightens_sub_second_pttl_boundaries() {
    let (url, state) = spawn_fake_redis().await;
    let storage = fake_redis_storage(url);

    state
        .lock()
        .put_response("resp_1300", &json!({"id": "resp_1300"}), 1_300);
    let before = state.lock().expires_applied;
    storage
        .expire_response(&ResponseId::from("resp_1300"), Duration::from_secs(1))
        .await
        .unwrap();
    assert_eq!(state.lock().pttls.get("response:resp_1300"), Some(&1_000));
    assert_eq!(state.lock().expires_applied - before, 1);

    state
        .lock()
        .put_response("resp_800", &json!({"id": "resp_800"}), 800);
    let before = state.lock().expires_applied;
    storage
        .expire_response(&ResponseId::from("resp_800"), Duration::from_secs(1))
        .await
        .unwrap();
    assert_eq!(state.lock().pttls.get("response:resp_800"), Some(&800));
    assert_eq!(state.lock().expires_applied, before);

    storage
        .expire_response(&ResponseId::from("resp_800"), Duration::from_millis(500))
        .await
        .unwrap();
    assert_eq!(state.lock().pttls.get("response:resp_800"), Some(&500));
    assert_eq!(state.lock().expires_applied - before, 1);

    for (id, after) in [
        ("resp_zero", Duration::ZERO),
        ("resp_subms", Duration::from_micros(500)),
    ] {
        state.lock().put_response(id, &json!({"id": id}), 600_000);
        let before = state.lock().expires_applied;
        storage
            .expire_response(&ResponseId::from(id), after)
            .await
            .unwrap();
        assert_eq!(state.lock().pttls.get(&format!("response:{id}")), Some(&1));
        assert_eq!(state.lock().expires_applied - before, 1);
    }
}

#[tokio::test]
async fn expire_response_pipelines_single_key_scripts_in_one_round_trip() {
    let (url, state) = spawn_fake_redis().await;
    let storage = fake_redis_storage(url);

    let items: Vec<Value> = (0..6).map(|i| json!({"id": format!("item_{i}")})).collect();
    let raw = json!({"id": "resp_many", "output": items});
    state.lock().put_response("resp_many", &raw, -1);
    // Hold item EVALSHA replies until all 6 arrive together: serial item calls deadlock.
    state.lock().hold_item_evalshas_until = 6;

    tokio::time::timeout(
        Duration::from_secs(2),
        storage.expire_response(&ResponseId::from("resp_many"), Duration::from_secs(600)),
    )
    .await
    .expect("cold-start expiry must pipeline all 6 item keys together")
    .unwrap();
    {
        let guard = state.lock();
        assert_eq!(guard.script_loads, 1);
        assert_eq!(guard.pttls.get("response:resp_many"), Some(&600_000));
        for i in 0..6 {
            assert_eq!(
                guard.pttls.get(&format!("output_item:item_{i}")),
                Some(&600_000)
            );
        }
    }

    tokio::time::timeout(
        Duration::from_secs(2),
        storage.expire_response(&ResponseId::from("resp_many"), Duration::from_secs(300)),
    )
    .await
    .expect("warm expiry must pipeline all 6 item keys together")
    .unwrap();
    {
        let guard = state.lock();
        assert_eq!(guard.script_loads, 1);
        assert_eq!(guard.pttls.get("response:resp_many"), Some(&300_000));
        for i in 0..6 {
            assert_eq!(
                guard.pttls.get(&format!("output_item:item_{i}")),
                Some(&300_000)
            );
        }
    }

    state.lock().fail_key = Some("output_item:item_0".to_string());
    let err = tokio::time::timeout(
        Duration::from_secs(2),
        storage.expire_response(&ResponseId::from("resp_many"), Duration::from_secs(120)),
    )
    .await
    .expect("warm item error pipelines all 6 items without touching the hash")
    .unwrap_err();
    assert!(
        matches!(err, ResponseStorageError::StorageError(_)),
        "expected StorageError, got {err:?}"
    );
    assert_eq!(state.lock().pttls.get("response:resp_many"), Some(&300_000));
}

#[tokio::test]
async fn expire_response_surfaces_server_error_without_plain_expire_fallback() {
    let (url, state) = spawn_fake_redis().await;
    let storage = fake_redis_storage(url);
    state
        .lock()
        .put_response("resp_err", &json!({"id": "resp_err"}), 300_000);
    state.lock().fail_scripts = true;

    let err = storage
        .expire_response(&ResponseId::from("resp_err"), Duration::from_secs(600))
        .await
        .unwrap_err();
    assert!(
        matches!(err, ResponseStorageError::StorageError(_)),
        "expected StorageError, got {err:?}"
    );
    let guard = state.lock();
    assert_eq!(guard.pttls.get("response:resp_err"), Some(&300_000));
    assert!(
        guard.commands.iter().all(|(cmd, _, _)| cmd != "EXPIRE"),
        "must not fall back to plain EXPIRE: {:?}",
        guard.commands
    );
}

#[tokio::test]
async fn expire_response_truncated_pipeline_keeps_hash_until_output_items_expire() {
    let (url, state) = spawn_fake_redis().await;
    let storage = fake_redis_storage(url);

    let sha = EXPIRE_IF_EARLIER.get_hash().to_string();
    state
        .lock()
        .scripts
        .insert(sha, EXPIRE_IF_EARLIER_SCRIPT.to_string());
    let raw = json!({
        "id": "resp_trunc",
        "output": [{"id": "trunc_0"}, {"id": "trunc_1"}]
    });
    state.lock().put_response("resp_trunc", &raw, -1);
    state.lock().drop_after_evalsha = Some(1);

    let err = storage
        .expire_response(&ResponseId::from("resp_trunc"), Duration::from_secs(600))
        .await
        .unwrap_err();
    assert!(
        matches!(err, ResponseStorageError::Unavailable(_)),
        "expected Unavailable on dropped pipeline, got {err:?}"
    );
    let guard = state.lock();
    assert_eq!(guard.pttls.get("response:resp_trunc"), Some(&-1));
    assert_eq!(guard.pttls.get("output_item:trunc_0"), Some(&600_000));
    assert_eq!(guard.pttls.get("output_item:trunc_1"), Some(&-1));
}

#[tokio::test]
async fn expire_response_noscript_retry_preserves_other_errors_and_retries_only_noscript() {
    let (url, state) = spawn_fake_redis().await;
    let storage = fake_redis_storage(url);

    let raw = json!({
        "id": "resp_perm",
        "output": [{"id": "perm_0"}, {"id": "perm_1"}]
    });
    state.lock().put_response("resp_perm", &raw, -1);
    state.lock().fail_key_once = Some(("output_item:perm_0".into(), "NOPERM denied".into()));

    let err = storage
        .expire_response(&ResponseId::from("resp_perm"), Duration::from_secs(600))
        .await
        .unwrap_err();
    assert!(
        matches!(&err, ResponseStorageError::StorageError(msg) if msg.contains("NoPerm") && msg.contains("denied")),
        "expected NoPerm error to survive NOSCRIPT retry, got {err:?}"
    );
    {
        let guard = state.lock();
        assert_eq!(guard.script_loads, 1);
        assert_eq!(guard.pttls.get("response:resp_perm"), Some(&-1));
        assert_eq!(guard.pttls.get("output_item:perm_0"), Some(&-1));
        assert_eq!(guard.pttls.get("output_item:perm_1"), Some(&600_000));
        assert_eq!(
            guard.commands,
            vec![("EVALSHA".into(), "output_item:perm_1".into(), 600_000)]
        );
    }

    let (url2, state2) = spawn_fake_redis().await;
    let storage2 = fake_redis_storage(url2);
    let raw2 = json!({
        "id": "resp_perm2",
        "output": [{"id": "perm_2"}, {"id": "perm_3"}]
    });
    state2.lock().put_response("resp_perm2", &raw2, -1);
    state2.lock().fail_key_once = Some(("output_item:perm_2".into(), "NOPERM denied".into()));
    state2.lock().fail_load = true;

    let err = storage2
        .expire_response(&ResponseId::from("resp_perm2"), Duration::from_secs(600))
        .await
        .unwrap_err();
    assert!(
        matches!(&err, ResponseStorageError::StorageError(msg) if msg.contains("NoPerm") && msg.contains("denied")),
        "expected NoPerm error not to be masked by reload error, got {err:?}"
    );
    assert_eq!(state2.lock().pttls.get("response:resp_perm2"), Some(&-1));

    let (url3, state3) = spawn_fake_redis().await;
    let storage3 = fake_redis_storage(url3);
    let raw3 = json!({"id": "resp_retry_fail", "output": [{"id": "retry_0"}]});
    state3.lock().put_response("resp_retry_fail", &raw3, -1);
    state3.lock().fail_key_after_load =
        Some(("output_item:retry_0".into(), "ERR retry failed".into()));

    let err = storage3
        .expire_response(
            &ResponseId::from("resp_retry_fail"),
            Duration::from_secs(600),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(&err, ResponseStorageError::StorageError(msg) if msg.contains("retry failed")),
        "expected retry error to propagate, got {err:?}"
    );
    let guard3 = state3.lock();
    assert_eq!(guard3.script_loads, 1);
    assert_eq!(guard3.pttls.get("output_item:retry_0"), Some(&-1));
    assert_eq!(guard3.pttls.get("response:resp_retry_fail"), Some(&-1));
}

#[tokio::test]
async fn expire_response_surfaces_standalone_script_load_failure() {
    let (url, state) = spawn_fake_redis().await;
    let storage = fake_redis_storage(url);

    let raw = json!({"id": "resp_load_err", "output": [{"id": "load_0"}]});
    state.lock().put_response("resp_load_err", &raw, -1);
    state.lock().fail_load = true;

    let err = storage
        .expire_response(&ResponseId::from("resp_load_err"), Duration::from_secs(600))
        .await
        .unwrap_err();
    assert!(
        matches!(&err, ResponseStorageError::StorageError(msg) if msg.contains("load failed")),
        "expected standalone SCRIPT LOAD error, got {err:?}"
    );
    let guard = state.lock();
    assert_eq!(guard.script_loads, 0);
    assert_eq!(guard.pttls.get("response:resp_load_err"), Some(&-1));
    assert_eq!(guard.pttls.get("output_item:load_0"), Some(&-1));
}

#[derive(Default)]
enum DeleteFault {
    #[default]
    None,
    DropOnEvalsha,
    StallOnEvalsha(Arc<tokio::sync::Notify>),
    StallOnSecondDel(Arc<tokio::sync::Notify>),
    DropBeforeExec,
    FailItemDel(String),
    RecreateAfterExec {
        id: String,
        item_id: String,
        safety: String,
    },
}

#[derive(Default)]
struct DeleteFakeState {
    hashes: HashMap<String, HashMap<String, String>>,
    strings: HashMap<String, String>,
    zsets: HashMap<String, HashSet<String>>,
    scripts: HashMap<String, String>,
    commands: Vec<Vec<String>>,
    txns: Vec<Vec<Vec<String>>>,
    del_cmds: Vec<Vec<String>>,
    fault: DeleteFault,
}

impl DeleteFakeState {
    fn seed_response(
        &mut self,
        prefix: Option<&str>,
        id: &str,
        raw_col: &str,
        raw: Option<&Value>,
        safety_col: &str,
        safety: Option<&str>,
    ) {
        let key = |kind: &str, name: &str| match prefix {
            Some(owner) => format!("{owner}:{kind}:{name}"),
            None => format!("{kind}:{name}"),
        };
        let mut fields = HashMap::from([("id".to_string(), id.to_string())]);
        if let Some(raw) = raw {
            fields.insert(raw_col.to_string(), raw.to_string());
            for item_id in output_item_ids(raw) {
                self.strings
                    .insert(key("output_item", item_id), id.to_string());
            }
        }
        if let Some(safety) = safety {
            fields.insert(safety_col.to_string(), safety.to_string());
            self.zsets
                .entry(key("safety", &format!("{safety}:responses")))
                .or_default()
                .insert(id.to_string());
        }
        self.hashes.insert(key("response", id), fields);
    }

    fn apply_cmd(&mut self, args: &[String]) -> String {
        match args[0].to_ascii_uppercase().as_str() {
            "HGET" => match self
                .hashes
                .get(&args[1])
                .and_then(|fields| fields.get(&args[2]))
            {
                Some(v) => format!("${}\r\n{v}\r\n", v.len()),
                None => "$-1\r\n".to_string(),
            },
            "DEL" => {
                self.del_cmds.push(args[1..].to_vec());
                let mut removed = 0usize;
                for key in &args[1..] {
                    if self.hashes.remove(key).is_some() || self.strings.remove(key).is_some() {
                        removed += 1;
                    }
                }
                format!(":{removed}\r\n")
            }
            other => format!("-ERR unsupported command {other}\r\n"),
        }
    }

    fn run_take_out_gone(&mut self, script: &str, args: &[String]) -> String {
        assert_eq!(script, TAKE_OUT_GONE_SCRIPT, "unexpected script: {script}");
        let numkeys: usize = args[2].parse().unwrap();
        let index = &args[3];
        let record_keys = &args[4..3 + numkeys];
        let ids = &args[3 + numkeys..];
        for (rec_key, id) in record_keys.iter().zip(ids.iter()) {
            if !self.hashes.contains_key(rec_key) && !self.strings.contains_key(rec_key) {
                if let Some(set) = self.zsets.get_mut(index) {
                    set.remove(id);
                }
            }
        }
        "$-1\r\n".to_string()
    }
}

async fn spawn_delete_fake_redis() -> (String, Arc<parking_lot::Mutex<DeleteFakeState>>) {
    use tokio::io::AsyncWriteExt;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let state = Arc::new(parking_lot::Mutex::new(DeleteFakeState::default()));
    let server_state = Arc::clone(&state);
    #[expect(
        clippy::disallowed_methods,
        reason = "in-process loopback test server exits when the test runtime drops"
    )]
    tokio::spawn(async move {
        while let Ok((socket, _)) = listener.accept().await {
            let conn_state = Arc::clone(&server_state);
            #[expect(
                clippy::disallowed_methods,
                reason = "in-process loopback test connection exits when client drops"
            )]
            tokio::spawn(async move {
                let (read_half, mut write_half) = socket.into_split();
                let mut reader = tokio::io::BufReader::new(read_half);
                let mut in_multi = false;
                let mut dirty = false;
                let mut queued: Vec<Vec<String>> = Vec::new();
                while let Some(args) = read_resp_array(&mut reader).await {
                    let cmd = args[0].to_ascii_uppercase();
                    if !matches!(cmd.as_str(), "CLIENT" | "PING" | "MULTI" | "EXEC") {
                        let mut recorded = args.clone();
                        recorded[0] = cmd.clone();
                        conn_state.lock().commands.push(recorded);
                    }
                    if in_multi && cmd != "EXEC" {
                        let reply = if cmd == "DEL" {
                            let guard = conn_state.lock();
                            if let DeleteFault::FailItemDel(msg) = &guard.fault {
                                if args[1..].iter().any(|k| k.starts_with("output_item:")) {
                                    dirty = true;
                                    format!("-{msg}\r\n")
                                } else {
                                    queued.push(args);
                                    "+QUEUED\r\n".to_string()
                                }
                            } else {
                                queued.push(args);
                                "+QUEUED\r\n".to_string()
                            }
                        } else {
                            queued.push(args);
                            "+QUEUED\r\n".to_string()
                        };
                        if write_half.write_all(reply.as_bytes()).await.is_err() {
                            break;
                        }
                        continue;
                    }
                    let reply = match cmd.as_str() {
                        "CLIENT" => "+OK\r\n".to_string(),
                        "PING" => "+PONG\r\n".to_string(),
                        "MULTI" => {
                            in_multi = true;
                            dirty = false;
                            queued.clear();
                            "+OK\r\n".to_string()
                        }
                        "EXEC" => {
                            in_multi = false;
                            if matches!(conn_state.lock().fault, DeleteFault::DropBeforeExec) {
                                break;
                            }
                            if dirty {
                                dirty = false;
                                queued.clear();
                                "-EXECABORT Transaction discarded because of previous errors.\r\n"
                                    .to_string()
                            } else {
                                let mut guard = conn_state.lock();
                                guard.txns.push(queued.clone());
                                let mut out = format!("*{}\r\n", queued.len());
                                for q in queued.drain(..) {
                                    out.push_str(&guard.apply_cmd(&q));
                                }
                                if matches!(guard.fault, DeleteFault::RecreateAfterExec { .. }) {
                                    if let DeleteFault::RecreateAfterExec {
                                        id,
                                        item_id,
                                        safety,
                                    } = std::mem::take(&mut guard.fault)
                                    {
                                        let raw = json!({"id": id, "output": [{"id": item_id}]});
                                        guard.seed_response(
                                            None,
                                            &id,
                                            "raw_response",
                                            Some(&raw),
                                            "safety_identifier",
                                            Some(&safety),
                                        );
                                    }
                                }
                                out
                            }
                        }
                        "DEL" => {
                            let stall = {
                                let guard = conn_state.lock();
                                match &guard.fault {
                                    DeleteFault::StallOnSecondDel(n)
                                        if !guard.del_cmds.is_empty() =>
                                    {
                                        Some(Arc::clone(n))
                                    }
                                    _ => None,
                                }
                            };
                            if let Some(notify) = stall {
                                notify.notify_one();
                                std::future::pending::<()>().await;
                            }
                            let mut guard = conn_state.lock();
                            if let DeleteFault::FailItemDel(msg) = &guard.fault {
                                if args[1..].iter().any(|k| k.starts_with("output_item:")) {
                                    format!("-{msg}\r\n")
                                } else {
                                    guard.apply_cmd(&args)
                                }
                            } else {
                                guard.apply_cmd(&args)
                            }
                        }
                        "HGET" => conn_state.lock().apply_cmd(&args),
                        "EVALSHA" => {
                            let stall = {
                                let guard = conn_state.lock();
                                match &guard.fault {
                                    DeleteFault::DropOnEvalsha => break,
                                    DeleteFault::StallOnEvalsha(n) => Some(Arc::clone(n)),
                                    _ => None,
                                }
                            };
                            if let Some(notify) = stall {
                                notify.notify_one();
                                std::future::pending::<()>().await;
                            }
                            let mut guard = conn_state.lock();
                            if let Some(script) = guard.scripts.get(&args[1]).cloned() {
                                guard.run_take_out_gone(&script, &args)
                            } else {
                                "-NOSCRIPT No matching script. Please use EVAL.\r\n".to_string()
                            }
                        }
                        "SCRIPT"
                            if args
                                .get(1)
                                .is_some_and(|sub| sub.eq_ignore_ascii_case("LOAD")) =>
                        {
                            let mut guard = conn_state.lock();
                            let sha = redis::Script::new(&args[2]).get_hash().to_string();
                            guard.scripts.insert(sha.clone(), args[2].clone());
                            format!("${}\r\n{sha}\r\n", sha.len())
                        }
                        other => format!("-ERR unknown command {other}\r\n"),
                    };
                    if write_half.write_all(reply.as_bytes()).await.is_err() {
                        break;
                    }
                }
            });
        }
    });
    (format!("redis://{addr}"), state)
}

fn is_index_cleanup(cmd: &[String]) -> bool {
    matches!(cmd[0].as_str(), "EVALSHA" | "EVAL" | "ZREM")
}

fn delete_fake_storage(url: String, schema: Option<SchemaConfig>) -> RedisResponseStorage {
    RedisResponseStorage::new(
        RedisStore::new(RedisConfig {
            url,
            pool_max: 2,
            op_timeout_secs: 5,
            schema,
            retention_days: None,
        })
        .expect("pool builds without connecting"),
    )
}

#[tokio::test]
async fn delete_response_deletes_output_items_atomically_when_take_out_gone_fails() {
    let (url, state) = spawn_delete_fake_redis().await;
    let storage = delete_fake_storage(url, None);

    let raw = json!({"id": "resp_1", "output": [{"id": "rs_1"}, {"id": "msg_1"}]});
    {
        let mut guard = state.lock();
        guard.seed_response(
            None,
            "resp_1",
            "raw_response",
            Some(&raw),
            "safety_identifier",
            Some("sid_1"),
        );
        guard.fault = DeleteFault::DropOnEvalsha;
    }

    let err = storage
        .delete_response(&ResponseId::from("resp_1"))
        .await
        .unwrap_err();
    assert!(
        matches!(err, ResponseStorageError::Unavailable(_)),
        "expected transport failure from take_out_gone, got {err:?}"
    );

    let guard = state.lock();
    assert!(!guard.hashes.contains_key("response:resp_1"));
    assert!(
        !guard.strings.contains_key("output_item:rs_1")
            && !guard.strings.contains_key("output_item:msg_1"),
        "output-item keys must not be orphaned after take_out_gone fails: {:?}",
        guard.strings
    );
    assert_eq!(
        guard.del_cmds,
        vec![vec![
            "output_item:rs_1".to_string(),
            "output_item:msg_1".to_string(),
            "response:resp_1".to_string(),
        ]]
    );
    assert_eq!(guard.txns.len(), 1);
    assert_eq!(
        guard.txns[0],
        vec![
            vec![
                "HGET".to_string(),
                "response:resp_1".to_string(),
                "safety_identifier".to_string(),
            ],
            vec![
                "DEL".to_string(),
                "output_item:rs_1".to_string(),
                "output_item:msg_1".to_string(),
                "response:resp_1".to_string(),
            ],
        ]
    );
}

#[tokio::test]
async fn delete_response_cancellation_at_take_out_gone_never_orphans_output_items() {
    let (url, state) = spawn_delete_fake_redis().await;
    let storage = delete_fake_storage(url, None);
    let arrived = Arc::new(tokio::sync::Notify::new());
    let raw = json!({"id": "resp_cancel", "output": [{"id": "c_rs"}, {"id": "c_msg"}]});
    {
        let mut guard = state.lock();
        guard.seed_response(
            None,
            "resp_cancel",
            "raw_response",
            Some(&raw),
            "safety_identifier",
            Some("sid_cancel"),
        );
        guard.fault = DeleteFault::StallOnEvalsha(Arc::clone(&arrived));
    }

    {
        let id = ResponseId::from("resp_cancel");
        let delete = storage.delete_response(&id);
        tokio::pin!(delete);
        tokio::select! {
            res = &mut delete => panic!("expected cancellation at take_out_gone, got {res:?}"),
            () = arrived.notified() => {}
        }
    }

    let guard = state.lock();
    assert!(!guard.hashes.contains_key("response:resp_cancel"));
    assert!(
        !guard.strings.contains_key("output_item:c_rs")
            && !guard.strings.contains_key("output_item:c_msg"),
        "cancellation at take_out_gone must not orphan item keys: {:?}",
        guard.strings
    );
}

#[tokio::test]
async fn delete_response_with_skipped_safety_identifier_deletes_in_one_del() {
    let (url, state) = spawn_delete_fake_redis().await;
    let mut skipped = SchemaConfig::default();
    skipped
        .responses
        .skip_columns
        .insert("safety_identifier".to_string());
    let storage = delete_fake_storage(url, Some(skipped));
    let second_del = Arc::new(tokio::sync::Notify::new());
    let raw = json!({"id": "resp_skip", "output": [{"id": "s_rs"}, {"id": "s_msg"}]});
    {
        let mut guard = state.lock();
        guard.seed_response(
            None,
            "resp_skip",
            "raw_response",
            Some(&raw),
            "safety_identifier",
            None,
        );
        guard.fault = DeleteFault::StallOnSecondDel(Arc::clone(&second_del));
    }

    let id = ResponseId::from("resp_skip");
    let outcome = tokio::select! {
        res = storage.delete_response(&id) => Some(res),
        () = second_del.notified() => None,
    };
    assert!(
        matches!(outcome, Some(Ok(()))),
        "skipping safety_identifier must delete hash and items in one DEL, got {outcome:?}"
    );
    let guard = state.lock();
    assert!(!guard.hashes.contains_key("response:resp_skip"));
    assert!(
        !guard.strings.contains_key("output_item:s_rs")
            && !guard.strings.contains_key("output_item:s_msg"),
        "output-item keys must not remain after skip-safety delete: {:?}",
        guard.strings
    );
    assert_eq!(
        guard.del_cmds,
        vec![vec![
            "output_item:s_rs".to_string(),
            "output_item:s_msg".to_string(),
            "response:resp_skip".to_string(),
        ]]
    );
}

#[tokio::test]
async fn delete_response_does_not_clobber_output_items_restored_after_exec() {
    let (url, state) = spawn_delete_fake_redis().await;
    let storage = delete_fake_storage(url, None);
    let raw = json!({"id": "resp_race", "output": [{"id": "race_item"}]});
    {
        let mut guard = state.lock();
        guard.seed_response(
            None,
            "resp_race",
            "raw_response",
            Some(&raw),
            "safety_identifier",
            Some("sid_race"),
        );
        guard.fault = DeleteFault::RecreateAfterExec {
            id: "resp_race".to_string(),
            item_id: "race_item".to_string(),
            safety: "sid_race".to_string(),
        };
    }

    storage
        .delete_response(&ResponseId::from("resp_race"))
        .await
        .unwrap();
    let guard = state.lock();
    assert!(guard.hashes.contains_key("response:resp_race"));
    assert!(
        guard.strings.contains_key("output_item:race_item"),
        "output item of a response re-stored after EXEC must not be clobbered"
    );
    assert!(guard
        .zsets
        .get("safety:sid_race:responses")
        .is_some_and(|s| s.contains("resp_race")));
    assert!(guard.commands.iter().all(|cmd| cmd[0] != "ZREM"));
}

#[tokio::test]
async fn delete_response_aborted_transaction_leaves_hash_and_items_intact() {
    let (url, state) = spawn_delete_fake_redis().await;
    let storage = delete_fake_storage(url, None);
    let raw = json!({"id": "resp_abort", "output": [{"id": "a_rs"}, {"id": "a_msg"}]});
    {
        let mut guard = state.lock();
        guard.seed_response(
            None,
            "resp_abort",
            "raw_response",
            Some(&raw),
            "safety_identifier",
            Some("sid_abort"),
        );
        guard.fault = DeleteFault::FailItemDel("NOPERM denied".to_string());
    }

    let err = storage
        .delete_response(&ResponseId::from("resp_abort"))
        .await
        .unwrap_err();
    assert!(
        matches!(err, ResponseStorageError::StorageError(_)),
        "expected StorageError on NOPERM/EXECABORT, got {err:?}"
    );
    {
        let guard = state.lock();
        assert!(guard.hashes.contains_key("response:resp_abort"));
        assert!(guard.strings.contains_key("output_item:a_rs"));
        assert!(guard.strings.contains_key("output_item:a_msg"));
        assert!(guard
            .zsets
            .get("safety:sid_abort:responses")
            .is_some_and(|s| s.contains("resp_abort")));
        assert!(guard.commands.iter().all(|cmd| !is_index_cleanup(cmd)));
    }

    let (url2, state2) = spawn_delete_fake_redis().await;
    let storage2 = delete_fake_storage(url2, None);
    {
        let mut guard = state2.lock();
        guard.seed_response(
            None,
            "resp_drop",
            "raw_response",
            Some(&raw),
            "safety_identifier",
            Some("sid_drop"),
        );
        guard.fault = DeleteFault::DropBeforeExec;
    }

    let err = storage2
        .delete_response(&ResponseId::from("resp_drop"))
        .await
        .unwrap_err();
    assert!(
        matches!(err, ResponseStorageError::Unavailable(_)),
        "expected Unavailable when connection drops before EXEC, got {err:?}"
    );
    {
        let guard = state2.lock();
        assert!(guard.hashes.contains_key("response:resp_drop"));
        assert!(guard.strings.contains_key("output_item:a_rs"));
        assert!(guard.strings.contains_key("output_item:a_msg"));
        assert!(guard
            .zsets
            .get("safety:sid_drop:responses")
            .is_some_and(|s| s.contains("resp_drop")));
        assert!(guard.commands.iter().all(|cmd| !is_index_cleanup(cmd)));
    }

    let (url3, state3) = spawn_delete_fake_redis().await;
    let mut skipped = SchemaConfig::default();
    skipped
        .responses
        .skip_columns
        .insert("safety_identifier".to_string());
    let storage3 = delete_fake_storage(url3, Some(skipped));
    {
        let mut guard = state3.lock();
        guard.seed_response(
            None,
            "resp_skip_err",
            "raw_response",
            Some(&raw),
            "safety_identifier",
            None,
        );
        guard.fault = DeleteFault::FailItemDel("NOPERM denied".to_string());
    }

    let err = storage3
        .delete_response(&ResponseId::from("resp_skip_err"))
        .await
        .unwrap_err();
    assert!(
        matches!(err, ResponseStorageError::StorageError(_)),
        "expected StorageError on NOPERM DEL, got {err:?}"
    );
    let guard3 = state3.lock();
    assert!(guard3.hashes.contains_key("response:resp_skip_err"));
    assert!(guard3.strings.contains_key("output_item:a_rs"));
    assert!(guard3.strings.contains_key("output_item:a_msg"));
}

#[tokio::test]
async fn delete_response_handles_normal_missing_and_schema_cases() {
    let (url, state) = spawn_delete_fake_redis().await;
    let storage = delete_fake_storage(url, None);

    let raw_ok = json!({"id": "resp_ok", "output": [{"id": "ok_rs"}, {"id": "ok_msg"}]});
    let raw_no_sid = json!({"id": "resp_no_sid", "output": [{"id": "ns_1"}]});
    let raw_empty = json!({"id": "resp_empty", "output": []});
    {
        let mut guard = state.lock();
        guard.seed_response(
            None,
            "resp_ok",
            "raw_response",
            Some(&raw_ok),
            "safety_identifier",
            Some("sid_ok"),
        );
        guard.seed_response(
            None,
            "resp_no_sid",
            "raw_response",
            Some(&raw_no_sid),
            "safety_identifier",
            None,
        );
        guard.seed_response(
            None,
            "resp_empty",
            "raw_response",
            Some(&raw_empty),
            "safety_identifier",
            Some("sid_empty"),
        );
    }

    storage
        .delete_response(&ResponseId::from("resp_ok"))
        .await
        .unwrap();
    {
        let guard = state.lock();
        assert!(!guard.hashes.contains_key("response:resp_ok"));
        assert!(!guard.strings.contains_key("output_item:ok_rs"));
        assert!(!guard.strings.contains_key("output_item:ok_msg"));
        assert!(guard
            .zsets
            .get("safety:sid_ok:responses")
            .is_some_and(HashSet::is_empty));
        assert_eq!(guard.del_cmds.len(), 1);
        assert!(guard.commands.iter().all(|cmd| cmd[0] != "ZREM"));
    }

    let before_no_sid = state.lock().commands.len();
    storage
        .delete_response(&ResponseId::from("resp_no_sid"))
        .await
        .unwrap();
    {
        let guard = state.lock();
        assert!(!guard.hashes.contains_key("response:resp_no_sid"));
        assert!(!guard.strings.contains_key("output_item:ns_1"));
        assert_eq!(guard.del_cmds.len(), 2);
        assert_eq!(
            guard.del_cmds.last(),
            Some(&vec![
                "output_item:ns_1".to_string(),
                "response:resp_no_sid".to_string(),
            ])
        );
        assert!(guard.commands[before_no_sid..]
            .iter()
            .all(|cmd| !is_index_cleanup(cmd)));
    }

    storage
        .delete_response(&ResponseId::from("resp_empty"))
        .await
        .unwrap();
    {
        let guard = state.lock();
        assert!(!guard.hashes.contains_key("response:resp_empty"));
        assert!(guard
            .zsets
            .get("safety:sid_empty:responses")
            .is_some_and(HashSet::is_empty));
        assert_eq!(
            guard.del_cmds.last(),
            Some(&vec!["response:resp_empty".to_string()])
        );
    }

    let before_cmds = state.lock().commands.len();
    storage
        .delete_response(&ResponseId::from("resp_missing"))
        .await
        .unwrap();
    {
        let guard = state.lock();
        assert_eq!(
            guard.del_cmds.last(),
            Some(&vec!["response:resp_missing".to_string()])
        );
        assert!(guard.commands[before_cmds..]
            .iter()
            .all(|cmd| !is_index_cleanup(cmd)));
    }

    let (url_owned, state_owned) = spawn_delete_fake_redis().await;
    let mut owned = SchemaConfig {
        owner: Some("acme".to_string()),
        ..SchemaConfig::default()
    };
    owned
        .responses
        .columns
        .insert("raw_response".to_string(), "payload".to_string());
    owned
        .responses
        .columns
        .insert("safety_identifier".to_string(), "sid".to_string());
    let storage_owned = delete_fake_storage(url_owned, Some(owned));
    let raw_owned = json!({"id": "resp_own", "output": [{"id": "own_1"}]});
    state_owned.lock().seed_response(
        Some("acme"),
        "resp_own",
        "payload",
        Some(&raw_owned),
        "sid",
        Some("s_own"),
    );
    storage_owned
        .delete_response(&ResponseId::from("resp_own"))
        .await
        .unwrap();
    {
        let guard = state_owned.lock();
        assert!(!guard.hashes.contains_key("acme:response:resp_own"));
        assert!(!guard.strings.contains_key("acme:output_item:own_1"));
        assert!(guard
            .zsets
            .get("acme:safety:s_own:responses")
            .is_some_and(HashSet::is_empty));
        assert_eq!(
            guard.del_cmds,
            vec![vec![
                "acme:output_item:own_1".to_string(),
                "acme:response:resp_own".to_string(),
            ]]
        );
    }

    let (url_skip_raw, state_skip_raw) = spawn_delete_fake_redis().await;
    let mut skip_raw = SchemaConfig::default();
    skip_raw
        .responses
        .skip_columns
        .insert("raw_response".to_string());
    let storage_skip_raw = delete_fake_storage(url_skip_raw, Some(skip_raw));
    state_skip_raw.lock().seed_response(
        None,
        "resp_sr",
        "raw_response",
        None,
        "safety_identifier",
        Some("sid_sr"),
    );
    storage_skip_raw
        .delete_response(&ResponseId::from("resp_sr"))
        .await
        .unwrap();
    {
        let guard = state_skip_raw.lock();
        assert!(!guard.hashes.contains_key("response:resp_sr"));
        assert!(guard
            .zsets
            .get("safety:sid_sr:responses")
            .is_some_and(HashSet::is_empty));
        assert!(guard.commands.iter().all(
            |cmd| !(cmd[0] == "HGET" && cmd.get(2).map(String::as_str) == Some("raw_response"))
        ));
    }

    let (url_skip_sid, state_skip_sid) = spawn_delete_fake_redis().await;
    let mut skip_sid = SchemaConfig::default();
    skip_sid
        .responses
        .skip_columns
        .insert("safety_identifier".to_string());
    let storage_skip_sid = delete_fake_storage(url_skip_sid, Some(skip_sid));
    storage_skip_sid
        .delete_response(&ResponseId::from("resp_missing_skip_sid"))
        .await
        .unwrap();
    assert_eq!(
        state_skip_sid.lock().del_cmds,
        vec![vec!["response:resp_missing_skip_sid".to_string()]]
    );
}
