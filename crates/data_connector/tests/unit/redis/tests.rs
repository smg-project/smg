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
    ] {
        assert_eq!(
            built.get_hash(),
            redis::Script::new(&text).get_hash(),
            "the script built once is the script of its text: {text}"
        );
    }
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
