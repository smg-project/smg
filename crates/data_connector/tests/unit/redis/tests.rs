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
    // The object field is read only when the schema has one.
    assert!(script.contains("if ARGV[1] ~= '' then raw = redis.call('HGET', KEYS[1], ARGV[1]) end"));
    // Without it, or without the field in the hash, the hash itself
    // decides between missing and open.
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
    // Everything a stored record carries is written in the one run, after
    // the check: the fields, one key per output item under the retention
    // (a plain SET without one), the hash's expiry.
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
fn store_script_writes_the_identifier_entry_in_the_run_of_the_record() {
    let script = store_script(false);
    let check = script.find("return 'held'").expect("the tenant check");
    // The entry under the last key, scored by ARGV[6], with the record's
    // expiry; the output-item keys stop short of that key.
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

/// Both sides of the take-out's check on a live server: an id whose record
/// stands (a response stored again under it since the read that found it
/// gone) stays in the index, an id whose record is gone leaves it. The plain
/// `ZREM` takes the id of a standing record out: the control.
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

    // Names of this run alone: an index that holds two ids, one record stands.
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

/// A response stored again under another identifier is a response of that one
/// alone, on a live server: its id stays in the index of the first identifier,
/// and the list and the delete by the first reach it no more; the list by the
/// second answers it and the record reads by its id.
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

    // Names of this run alone: one response, stored under a first identifier
    // and then again under a second.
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
    // What the stores leave: the index of the first still holds the id. The
    // pool holds one connection, so this read gives it back before the store
    // asks for it again.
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

    // The names of this run leave the server.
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

/// A server error as the client reads it off the wire.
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

/// A server that answers the take-out's script with an error gets the plain
/// `ZREM` behind it: handed a script that answers what a slot-checking server
/// answers, one that answers a plain error and one that answers a code the
/// client has no kind for, the helper takes the id out behind each. Handed a
/// script that runs and takes nothing out, it leaves the id: the control.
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

    // Names of this run alone: an index that holds one id whose record is gone.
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

/// A conversation's index as a script: its links in the order of a read, each with
/// whether its row is still there. It answers as the store does and keeps the count of
/// every read of the index.
struct ScriptedIndex {
    links: Vec<(String, bool)>,
    /// How many links before a cursor share its score: a read behind it answers them first.
    ties: usize,
    /// A link that leaves the index behind the first read.
    leaves: Option<&'static str>,
    /// A link written again behind the first read: it moves to the end of the index,
    /// before the `newer` links.
    moves: Option<&'static str>,
    /// How many links were written behind a link written again.
    newer: usize,
    /// The read runs newest first.
    newest_first: bool,
    asked: Vec<usize>,
    /// How many times the links of one score were counted.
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

/// A list read goes on past a row that expired, behind a cursor too, while it owes rows
/// and the index may hold more, and so it does behind a cursor that 32 links of its
/// score read before; a read that met neither reads the index once, and a further
/// batch with no live row ends the read. A link read again leaves its batch short
/// as an expired row does, and the next batch starts behind the last link read. Newest
/// first, a batch that held a live row and ends in an expired one ends it too.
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
    // The links of `head`, then a run of expired rows, then those of `tail`.
    let run = |head: &[(String, bool)], expired_rows: usize, tail: &[&str]| {
        let mut links = head.to_vec();
        links.extend((0..expired_rows).map(|i| expired(&format!("X{i}"))));
        links.extend(tail.iter().map(|id| live(id)));
        links
    };
    // 32 links that share the score of K and read before it, then K, A and B.
    let tied = || {
        let mut links: Vec<_> = (0..32).map(|i| live(&format!("S{i}"))).collect();
        links.extend([live("K"), live("A"), live("B")]);
        links
    };
    // A and C, then B1 to B32: behind 32 expired rows a count of 34 lists them all.
    let bs: Vec<String> = (1..=32).map(|i| format!("B{i}")).collect();
    let acb: Vec<&str> = ["A", "C"]
        .into_iter()
        .chain(bs.iter().map(String::as_str))
        .collect();
    let acb_rows = acb.join(" ");
    let stride = EXPIRED_STRIDE;

    // The case, the index, the cursor, the count, the rows answered, the counts asked of
    // the index behind the first read.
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

/// A list read says the list ended only where the index holds no link behind the last
/// row it lists. A full page that a link follows does not say so: not where that link's
/// row expired, not where 33 expired rows stand behind the page, not where links share
/// one score, and not where a further batch read a link past the count. A read from the
/// head asks one id beyond its count, so a list that fills its first page exactly says
/// it ended, as it does behind a cursor, and a count of 0 says so over an empty list.
#[tokio::test]
async fn a_list_read_says_the_list_ended_only_behind_its_last_link() {
    // The links of a script in the order of a read: the row of an `X` link expired.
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
    // 31 expired links and 33 live ones at one score: a read behind L2 answers them all.
    let tie: String = (1..=31)
        .map(|i| format!("X{i} "))
        .chain((1..=33).map(|i| format!("L{i} ")))
        .collect();
    let tied_rows: Vec<String> = (1..=33).map(|i| format!("L{i}")).collect();
    let tied_rows = tied_rows.join(" ");

    // The case, the links, the ties, the link that leaves, the cursor, the count, then
    // the rows listed and whether the list ended.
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

/// A scripted index whose cursor leaves it between the two commands of one read: the
/// score read of read `under` finds the cursor and its range read no longer holds it.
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
            // The range read answers every link from the cursor's score on but the cursor.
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

/// A read that finds its cursor by the score and comes back without it (the link left
/// the index between the two commands of the read) tells nothing of what stands behind
/// the cursor: the list read keeps none of its links and does not say the list ended,
/// behind the caller's cursor and behind its own in a further batch.
#[tokio::test]
async fn a_list_read_whose_cursor_leaves_under_a_read_does_not_end_the_list() {
    let live = |id: &str| (id.to_string(), true);
    let expired = |id: &str| (id.to_string(), false);
    let mut said = Vec::new();
    for (links, after, under) in [
        // The caller's cursor K leaves under the first read: A and B stand behind it.
        (vec![live("K"), live("A"), live("B")], Some("K"), 0),
        // The first batch is short by X and lists A; A leaves under the read behind it:
        // B and C stand behind it.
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

/// The list walk as it stood before it answered whether the list ended, over an index
/// that holds no link written again: the rows a read lists are pinned to it.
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

/// Over every layout of up to four segments, each a live row or a run of 1, 31, 32 or
/// 33 expired ones, read in both orders in pages of 1, 2 and 3 rows from the head and
/// behind every live row: a read lists the rows the walk by batches lists, and it says
/// the list ended exactly where no link stands behind its last row (with no row listed,
/// behind its cursor).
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
                        // The place behind the last row listed, else behind the cursor.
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

/// A read behind a cursor that more links share the score of than the read asks for
/// lists the rows behind the cursor: it does not answer an empty page over live rows.
#[tokio::test]
async fn a_list_read_behind_a_cursor_late_among_tied_links_lists_the_rows_behind_it() {
    let live = |id: &str| (id.to_string(), true);
    // 33 links that share the score of K and read before it, then K and A.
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

/// Over a cursor behind 0 to 110 links that share its score, with 0 to 3 live rows
/// behind it, read in both orders in pages of 1, 2 and 3 rows: every read lists the
/// rows its count asks and none says the list ended while a row follows its page.
/// Where fewer than `limit + 31` such links stand before the cursor, the first read
/// reaches behind it: where it holds as many links there as the count asks, or the
/// index did not fill it, the read lists the rows of the walk by batches and asks the
/// index once, as before; where it holds fewer and the index filled it (32 such links
/// or more), the walk by batches stops short and the read asks one further batch.
/// With `limit + 31` such links or more the first read is full and holds none, and
/// the walk by batches lists no row: the read counts the links of the score once and
/// asks the index `ties / (limit + 31)` further times. Where its last read holds as
/// many links behind the cursor as the count asks, or the index did not fill it, it
/// asks nothing more and says the list ended only where it listed every row and the
/// index did not fill that read; else it goes on by batches of the stride.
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
                        // The first read holds this many links behind the cursor at most.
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
                    // The last read starts at the last link of the read before it, so it
                    // holds this many links behind the cursor at most.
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

/// A link that leaves the index under a read that reads on lets the cursor slip behind
/// the place the next read starts at. The read does not look for it past the links
/// that shared its score: it asks the index once more and no further, whatever follows.
#[tokio::test]
async fn a_list_read_reads_on_no_further_than_the_links_that_share_its_cursors_score() {
    let live = |id: String| (id, true);
    // 32 links that share the score of K and read before it, K, then 200 rows.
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

/// With one row behind the cursor a further read can come back without the cursor. A
/// link before the cursor left the index: the read starts at the row behind the cursor
/// and the index does not fill it. Or the cursor itself left: the read starts at the
/// head of the index. Such a read tells nothing of what stands behind the cursor, so
/// the list read lists no row and does not say the list ended, as the first read alone
/// would not.
#[tokio::test]
async fn a_list_read_that_loses_its_cursor_while_reading_on_does_not_end_the_list() {
    for leaves in ["S0", "K"] {
        // 32 links that share the score of K and read before it, K, then one row.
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

/// The read's own cursor, behind a row that expired, late among links that share its
/// score: that read of the index is read on too, so the page lists the row behind it.
#[tokio::test]
async fn a_list_read_reads_on_behind_its_own_cursor_too() {
    // 64 links that share a score with the links behind them, K, a row that expired, A.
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
    // Behind K: a full read, then the one from K on, the step that holds its place;
    // behind the expired row: a full read that ends before it, one from K on.
    assert_eq!((index.asked, index.counted), (vec![1, 1, 32, 32], 2));
}

/// The further reads as a walk of every step from the first: what a read that is read on
/// must hold.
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

/// A read that is read on starts at the step that holds the cursor's place. Over many
/// layouts it holds the very links a walk of every step from the first ends on, and it
/// asks the index for them once, however many links read before the cursor.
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

/// A page behind a cursor that 3,376 links of its score read before asks the index for
/// links twice and counts the links of the score once: the first read, then the one at
/// the step that holds the cursor's place. A walk of every step from the first would
/// ask 66 further reads: 3,376 over the 51 of a step, rounded down.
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

/// A link before the cursor that leaves the index behind the count of its score moves
/// the cursor out of the step its place named: the read at that step does not hold it,
/// and the further reads take every step from the first, so the page lists the row a
/// walk of every step lists.
#[tokio::test]
async fn a_read_on_whose_cursor_left_its_step_takes_every_step_from_the_first() {
    // 64 links that share the score of K and read before it, K, then three rows.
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
    // The first read, the one at the step of the place, then the first step.
    assert_eq!((index.asked, index.counted), (vec![1, 1, 1], 1));
}

/// A scripted index whose count tells more links before a cursor than share its score:
/// what a cursor written again between the read of its score and the count leaves.
struct TellsAPlacePastTheLinks {
    index: ScriptedIndex,
    /// The links of the score the count tells, where not those of the index.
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

/// 64 links that share the score of K and read before it, K, then three rows, under a
/// count that tells a place past the links of the score, `links` of them where set.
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

/// A count that tells more links before the cursor than share its score names no place:
/// where those links fill more than one step no read is asked at it, and the further
/// reads take every step from the first, so the page lists the row a walk of every step
/// lists.
#[tokio::test]
async fn a_place_past_the_links_of_the_score_asks_no_read_of_its_own() {
    // The count tells the 65 links of the index and 129 before the cursor.
    let mut index = a_cursor_behind_64_tied_links(None);
    let (items, ended) = list_walk(&mut index, Some("K".to_string()), 1)
        .await
        .unwrap();
    let rows: Vec<&str> = items.iter().map(|item| item.id.0.as_str()).collect();
    assert_eq!((rows, ended), (vec!["A0"], false));
    // The first read, then the two steps that reach the cursor: none at the place told.
    assert_eq!((index.index.asked, index.index.counted), (vec![1, 1, 1], 1));
}

/// Where the links of the score fill no step, the walk of every step has no step to
/// take, so the read at the place is still asked: it alone can hold the cursor, and the
/// page lists the row behind it.
#[tokio::test]
async fn a_place_past_links_that_fill_no_step_is_still_read() {
    // The count tells 8 links of the score and 72 before the cursor: the place is 64,
    // where K stands.
    let mut index = a_cursor_behind_64_tied_links(Some(8));
    let (items, ended) = list_walk(&mut index, Some("K".to_string()), 1)
        .await
        .unwrap();
    let rows: Vec<&str> = items.iter().map(|item| item.id.0.as_str()).collect();
    assert_eq!((rows, ended), (vec!["A0"], false));
    // The first read and the read at the place told.
    assert_eq!((index.index.asked, index.index.counted), (vec![1, 1], 1));
}

/// Where the links of the score fill exactly one step, the read at the place starts past
/// the cursor and the walk of every step has no step to take: no further read is asked,
/// and the page lists nothing of the first read while more may follow, as with that read.
#[tokio::test]
async fn a_place_past_links_that_fill_one_step_asks_no_read_of_its_own() {
    // The count tells 32 links of the score and 96 before the cursor: the place is 96,
    // past K, which stands at 64.
    let mut index = a_cursor_behind_64_tied_links(Some(32));
    let (items, ended) = list_walk(&mut index, Some("K".to_string()), 1)
        .await
        .unwrap();
    let rows: Vec<&str> = items.iter().map(|item| item.id.0.as_str()).collect();
    assert_eq!((rows, ended), (Vec::<&str>::new(), false));
    // The first read alone: none at the place told and no step to walk.
    assert_eq!((index.index.asked, index.index.counted), (vec![1], 1));
}

/// The place the index tells, on a live server and in both orders: of five links that
/// share a score, with one link of an earlier score and one of a later beside them, it
/// tells five links and how many of them read before the cursor in the order of the
/// read. A read behind the cursor that leaves out that many links starts at the cursor
/// itself: the read [`read_on_to_cursor`] asks at the cursor's place. A cursor the index
/// does not hold has no place.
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

    // An index of this run alone: a link of an earlier score, five of one score, a link
    // of a later score.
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

/// A lookup by an output item answers from a pool of one connection: the read of the
/// item key gives its connection back before the record is read.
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

    // A record of this run alone, with one output item.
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

/// A page behind a cursor lists its count while rows follow it, also where 32 links
/// share the score of the cursor and read before it: the first read of the index then
/// holds one link behind the cursor, and the rows behind that link are still owed. The
/// read goes on once: two reads of the index and no count of a score.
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

/// A walk by pages loses no row to links that share a score. Over an index of up to 72
/// live links where each cursor has `ties` links of its score before it, as many as
/// stand before it at most (the last value: every link shares one score), pages of 1
/// to 3 rows are read as the items route reads them: from the head, each behind the
/// last row of the page before it, for as long as a page is full and does not say the
/// list ended. Every row is listed once, in the order of the index.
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
                    // The route asks a further page only behind a full one the store did
                    // not end; a walk that lists a row twice ends here too.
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
    hold_evalsha_until: usize,
    drop_after_evalsha: Option<usize>,
    script_loads: usize,
    expires_applied: usize,
    fail_scripts: bool,
    fail_load: bool,
    fail_key: Option<String>,
    fail_key_once: Option<(String, String)>,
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
                            } else if guard.fail_scripts
                                || guard.fail_key.as_deref() == Some(args[3].as_str())
                            {
                                "-ERR script failed\r\n".to_string()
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
                    let hold = conn_state.lock().hold_evalsha_until;
                    if cmd == "EVALSHA" && hold > 1 {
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
    RedisResponseStorage::new(
        RedisStore::new(RedisConfig {
            url,
            pool_max: 2,
            op_timeout_secs: 5,
            schema: None,
            retention_days: Some(30),
        })
        .expect("pool builds without connecting"),
    )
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
    // Hold every EVALSHA reply until all 7 keys arrive on the socket: a serial caller deadlocks.
    state.lock().hold_evalsha_until = 7;

    tokio::time::timeout(
        Duration::from_secs(2),
        storage.expire_response(&ResponseId::from("resp_many"), Duration::from_secs(600)),
    )
    .await
    .expect("cold-start expiry must pipeline all 7 keys together")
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
    .expect("warm expiry must pipeline all 7 keys together")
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
    .expect("mid-pipeline error still sends all 7 keys together")
    .unwrap_err();
    assert!(
        matches!(err, ResponseStorageError::StorageError(_)),
        "expected StorageError, got {err:?}"
    );
    assert_eq!(state.lock().pttls.get("response:resp_many"), Some(&120_000));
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

    let raw = json!({"id": "resp_perm", "output": [{"id": "perm_0"}]});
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
        assert_eq!(guard.pttls.get("response:resp_perm"), Some(&600_000));
        assert_eq!(guard.pttls.get("output_item:perm_0"), Some(&-1));
        assert_eq!(
            guard.commands,
            vec![("EVALSHA".into(), "response:resp_perm".into(), 600_000)]
        );
    }

    let (url2, state2) = spawn_fake_redis().await;
    let storage2 = fake_redis_storage(url2);
    let raw2 = json!({"id": "resp_perm2", "output": [{"id": "perm_1"}]});
    state2.lock().put_response("resp_perm2", &raw2, -1);
    state2.lock().fail_key_once = Some(("output_item:perm_1".into(), "NOPERM denied".into()));
    state2.lock().fail_load = true;

    let err = storage2
        .expire_response(&ResponseId::from("resp_perm2"), Duration::from_secs(600))
        .await
        .unwrap_err();
    assert!(
        matches!(&err, ResponseStorageError::StorageError(msg) if msg.contains("NoPerm") && msg.contains("denied")),
        "expected NoPerm error not to be masked by reload error, got {err:?}"
    );
}
