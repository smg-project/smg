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
        "for i = 4, #ARGV - 1, 2 do redis.call('HSET', KEYS[1], ARGV[i], ARGV[i + 1]) end",
        "for k = 2, #KEYS do",
        "if ARGV[3] == '' then redis.call('SET', KEYS[k], ARGV[2]) \
             else redis.call('SETEX', KEYS[k], ARGV[3], ARGV[2]) end",
        "if ARGV[3] ~= '' then redis.call('EXPIRE', KEYS[1], ARGV[3]) end",
    ] {
        let at = script
            .find(write)
            .unwrap_or_else(|| panic!("the script writes: {write}"));
        assert!(at > check, "written after the status check: {write}");
    }
    assert!(script.trim_end().ends_with("return 'stored'"));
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
        (0, false, 0),
        (100, false, 100),
        (100, true, 132),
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
}

impl LinkReads for ScriptedIndex {
    fn newest_first(&self) -> bool {
        self.newest_first
    }

    async fn links(&mut self, after: Option<&str>, count: usize) -> ConversationItemResult<Links> {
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
        let from = cursor.map_or(0, |at| at.saturating_sub(self.ties));
        let asked = index_count(count, cursor.is_some()).unsigned_abs();
        let ids: Vec<String> = self.links[from..]
            .iter()
            .take(asked)
            .map(|(id, _)| id.clone())
            .collect();
        Ok(Links {
            full: ids.len() >= asked,
            behind_cursor: cursor.is_some(),
            ids,
        })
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
/// and the index may hold more; a read that met no such row reads the index once, and a
/// further batch with no live row ends the read. A link read again leaves its batch short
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
            "no expired row, a short batch behind a cursor that shares its score",
            ScriptedIndex {
                ties: 32,
                ..script(tied())
            },
            Some("K"),
            2,
            "A",
            vec![],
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
                ..script(vec![expired("X"), live("A"), live("B")])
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
        let items = list_walk(&mut index, after.map(str::to_string), limit)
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
