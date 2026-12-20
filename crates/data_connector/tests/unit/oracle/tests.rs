use std::{sync::mpsc, time::Instant};

use super::*;
use crate::StorageFailure;

#[test]
fn a_pooled_connect_the_bound_gave_up_on_does_not_hold_the_runtime_s_shutdown() {
    let (done_tx, done_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("a runtime of the test's own");
        let limiter = Arc::new(Semaphore::new(1));
        let verdict = runtime.block_on(async move {
            let permit = limiter.acquire_owned().await.expect("a permit");
            tokio::time::timeout(
                Duration::from_secs(1),
                connect_on_own_thread(permit, || {
                    std::thread::sleep(Duration::from_secs(30));
                    7u8
                }),
            )
            .await
        });
        assert!(verdict.is_err(), "the bound gives the verdict: {verdict:?}");
        let dropping = Instant::now();
        drop(runtime);
        let _ = done_tx.send(dropping.elapsed());
    });
    let took = done_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("the runtime shut down while the connect's thread still ran");
    assert!(took < Duration::from_secs(5), "the drop took {took:?}");
}

#[tokio::test]
async fn a_stalled_connect_keeps_its_permit_after_the_bound_dropped_the_wait() {
    let limiter = Arc::new(Semaphore::new(1));
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let permit = limiter.clone().acquire_owned().await.expect("a permit");
    let gave_up = tokio::time::timeout(
        Duration::from_millis(100),
        connect_on_own_thread(permit, move || {
            let _ = release_rx.recv();
            7u8
        }),
    )
    .await;
    assert!(
        gave_up.is_err(),
        "the bound gives up on the stalled connect: {gave_up:?}"
    );
    assert!(
        limiter.try_acquire().is_err(),
        "the stalled connect's thread holds the only permit after the bound dropped the wait"
    );
    release_tx
        .send(())
        .expect("the connect's thread waits for the release");
    let next = tokio::time::timeout(Duration::from_secs(10), limiter.acquire())
        .await
        .expect("the permit came back with the thread");
    assert!(next.is_ok(), "the limiter is open again: {next:?}");
}

#[expect(
    deprecated,
    reason = "the driver's two variants are its only public way to build a coded error"
)]
fn driver_error(code: i32, text: &str) -> oracle::Error {
    let error = oracle::DbError::new(code, 0, text, "dpiStmt_execute", "execute");
    if text.starts_with("DPI") {
        oracle::Error::DpiError(error)
    } else {
        oracle::Error::OciError(error)
    }
}

fn reads_as_unavailable(code: i32, text: &str) -> bool {
    ResponseStorageError::from_failure(map_oracle_error(driver_error(code, text))).is_unavailable()
}

#[test]
fn a_statement_on_a_connection_that_is_gone_reads_as_unavailable() {
    let lost = [
        (3113, "end-of-file on communication channel"),
        (3114, "not connected to ORACLE"),
        (3135, "connection lost contact"),
    ];
    let mut gone = vec![(0, "DPI-1010: not connected".to_string())];
    for (code, text) in lost {
        // On a statement the client library wraps the ORA code: its own error carries code 0.
        let wrapped = format!("DPI-1080: connection was closed by ORA-{code:05}");
        gone.push((0, format!("{wrapped}\nORA-{code:05}: {text}")));
        gone.push((code, format!("ORA-{code:05}: {text}")));
    }
    gone.push((
        0,
        "DPI-1080: connection was closed by ORA-00028\nORA-00028: your session has been killed"
            .to_string(),
    ));
    let storage_errors: Vec<&str> = gone
        .iter()
        .filter(|(code, text)| !reads_as_unavailable(*code, text))
        .filter_map(|(_, text)| text.lines().next())
        .collect();
    assert!(
        storage_errors.is_empty(),
        "read as storage errors: {storage_errors:?}"
    );
    let (code, text) = &gone[1];
    assert_eq!(
        map_oracle_error(driver_error(*code, text)),
        Failure::Unavailable(format!("Oracle error (code 0): {text}")),
        "the failure keeps the store's text"
    );
}

#[test]
fn a_statement_the_store_answered_stays_a_storage_error() {
    for (code, text) in [
        (1, "ORA-00001: unique constraint (APP.ITEMS_PK) violated"),
        (942, "ORA-00942: table or view does not exist"),
        (0, "DPI-1039: statement was already closed"),
    ] {
        assert!(!reads_as_unavailable(code, text), "{text}");
    }
    let uncoded = oracle::Error::new(ErrorKind::NullValue, "NULL value found");
    assert_eq!(
        map_oracle_error(uncoded),
        Failure::Storage("NULL value found".to_string())
    );
}

#[test]
fn the_identifier_filter_scopes_by_tenant_only_when_the_table_keeps_one() {
    let mut s = SchemaConfig::default().responses;
    let identifier = "user-1".to_string();
    let tenant = Some("t".to_string());
    let scope = || IdentifierScope {
        identifier: &identifier,
        tenant: &tenant,
    };
    let (filter, binds) = identifier_filter(&s, scope());
    assert_eq!(
        filter,
        "safety_identifier = :1 AND (tenant IS NULL OR tenant = :2)"
    );
    assert_eq!(binds.len(), 2);
    assert!(
        std::ptr::addr_eq(binds[0], &identifier),
        "the identifier is :1"
    );
    assert!(std::ptr::addr_eq(binds[1], &tenant), "the tenant is :2");

    s.skip_columns.insert("tenant".to_string());
    let (filter, binds) = identifier_filter(&s, scope());
    assert_eq!(filter, "safety_identifier = :1");
    assert_eq!(binds.len(), 1);
    assert!(std::ptr::addr_eq(binds[0], &identifier));
}

#[test]
fn the_responses_row_keeps_the_id_skips_the_skipped_and_appends_the_extras() {
    let mut s = SchemaConfig::default().responses;
    s.skip_columns.insert("id".to_string());
    s.skip_columns.insert("model".to_string());
    let row = ResponseRow::new(StoredResponse {
        id: ResponseId("resp_1".to_string()),
        previous_response_id: Some(ResponseId("resp_0".to_string())),
        input: serde_json::json!([]),
        created_at: Utc::now(),
        safety_identifier: None,
        model: Some("m".to_string()),
        conversation_id: None,
        raw_response: serde_json::json!({"id": "resp_1"}),
        tenant: None,
    })
    .expect("the JSON fields serialize");
    let extras = vec![("region", Some("eu".to_string()))];
    let (columns, binds) = row.columns_and_binds(&s, &extras);
    assert_eq!(
        columns,
        [
            "id",
            "previous_response_id",
            "input",
            "created_at",
            "safety_identifier",
            "conversation_id",
            "raw_response",
            "tenant",
            "region",
        ]
    );
    assert_eq!(binds.len(), columns.len());
}

#[test]
fn output_item_lookup_binds_the_id_into_the_json_path_and_takes_one_row() {
    let schema = SchemaConfig::default();
    let sql = find_by_output_item_sql(&schema, &build_response_select_base(&schema))
        .expect("raw_response is stored by default");
    assert!(
        sql.contains(
            "JSON_EXISTS(raw_response, '$.output[*]?(@.id == $iid)' PASSING :1 AS \"iid\")"
        ),
        "{sql}"
    );
    assert!(
        sql.ends_with(" ORDER BY created_at DESC) WHERE ROWNUM <= 1"),
        "{sql}"
    );
}

#[test]
fn output_item_lookup_needs_the_raw_response_column() {
    let mut schema = SchemaConfig::default();
    schema
        .responses
        .skip_columns
        .insert("raw_response".to_string());
    assert!(find_by_output_item_sql(&schema, "SELECT 1 FROM dual").is_none());
}

#[test]
fn link_sql_merges_on_the_conversation_and_item_key() {
    let (sql, binds) = link_sql(
        "links",
        &["conversation_id", "item_id", "added_at", "tenant"],
    );
    assert_eq!(
        sql,
        "MERGE INTO links t USING (SELECT :v1 AS conversation_id, :v2 AS item_id, \
             :v3 AS added_at FROM dual) s \
             ON (t.conversation_id = s.conversation_id AND t.item_id = s.item_id) \
             WHEN MATCHED THEN UPDATE SET t.added_at = s.added_at, t.tenant = :v4 \
             WHEN NOT MATCHED THEN INSERT (conversation_id, item_id, added_at, tenant) \
             VALUES (s.conversation_id, s.item_id, s.added_at, :v4)"
    );
    assert_eq!(binds, ["v1", "v2", "v3", "v4"]);
    let source = &sql[sql.find("USING (").unwrap()..sql.find(") s ON").unwrap()];
    assert!(!source.contains(":v4"), "{source}");
    let (sql, _) = link_sql("l", &["conversation_id", "item_id"]);
    assert!(!sql.contains("WHEN MATCHED"), "{sql}");
    assert!(
        sql.ends_with("VALUES (s.conversation_id, s.item_id)"),
        "{sql}"
    );
}

#[test]
fn link_items_sql_merges_the_batch_in_one_statement() {
    let sql = link_items_sql(
        "links",
        &["conversation_id", "item_id", "added_at", "tenant"],
        2,
    );
    assert_eq!(
        sql,
        "MERGE INTO links t USING (\
             SELECT :cid AS conversation_id, :iid0 AS item_id, :ts0 AS added_at FROM dual \
             UNION ALL \
             SELECT :cid AS conversation_id, :iid1 AS item_id, :ts1 AS added_at FROM dual) s \
             ON (t.conversation_id = s.conversation_id AND t.item_id = s.item_id) \
             WHEN MATCHED THEN UPDATE SET t.added_at = s.added_at, t.tenant = :ex0 \
             WHEN NOT MATCHED THEN INSERT (conversation_id, item_id, added_at, tenant) \
             VALUES (s.conversation_id, s.item_id, s.added_at, :ex0)"
    );
    let source = &sql[sql.find("USING (").unwrap()..sql.find(") s ON").unwrap()];
    assert!(!source.contains(":ex0"), "{source}");
}

#[test]
fn a_batch_keeps_the_last_stamp_of_a_repeated_item() {
    let t = |secs: i64| DateTime::<Utc>::from_timestamp(secs, 0).unwrap();
    let rows = last_stamp_per_item(vec![
        ("a".to_string(), t(1)),
        ("b".to_string(), t(2)),
        ("a".to_string(), t(3)),
        ("c".to_string(), t(4)),
        ("b".to_string(), t(5)),
    ]);
    assert_eq!(
        rows,
        vec![
            ("a".to_string(), t(3)),
            ("b".to_string(), t(5)),
            ("c".to_string(), t(4)),
        ]
    );
}

#[test]
fn update_if_open_sql_updates_the_row_under_its_id_only_while_its_status_is_open() {
    let open = oracle_open_predicate("raw_response");
    let (sql, binds) =
        update_if_open_sql("responses", &["id", "input", "raw_response"], Some(&open));
    assert_eq!(binds, ["v1", "v2", "v3"]);
    assert_eq!(
        sql,
        "UPDATE responses SET input = :v2, raw_response = :v3 WHERE id = :v1 AND \
             COALESCE(JSON_VALUE(raw_response, '$.status'), ' ') NOT IN ('completed', \
             'incomplete', 'failed', 'cancelled')"
    );
    let (plain, _) = update_if_open_sql("r", &["response_key", "input"], None);
    assert_eq!(plain, "UPDATE r SET input = :v2 WHERE response_key = :v1");
}

#[test]
fn create_item_sql_inserts_under_a_free_id_and_leaves_a_stored_row_as_it_is() {
    let (sql, binds) = create_item_sql("conversation_items", &["id", "item_type", "content"]);
    assert_eq!(
        sql,
        "MERGE INTO conversation_items t USING (SELECT :v1 AS id FROM dual) s ON (t.id = s.id) \
             WHEN NOT MATCHED THEN INSERT (id, item_type, content) VALUES (:v1, :v2, :v3)"
    );
    assert_eq!(binds, ["v1", "v2", "v3"]);
    let source = &sql[sql.find("USING (").unwrap()..sql.find(") s ON").unwrap()];
    assert!(!source.contains(":v3"), "{source}");
}

#[test]
fn store_response_sql_merges_on_the_id_and_binds_the_values_outside_the_source() {
    let (sql, binds) = store_response_sql("responses", &["id", "input", "raw_response"], None);
    assert_eq!(
        sql,
        "MERGE INTO responses t USING (SELECT :v1 AS id FROM dual) s ON (t.id = s.id) \
             WHEN MATCHED THEN UPDATE SET t.input = :v2, t.raw_response = :v3 \
             WHEN NOT MATCHED THEN INSERT (id, input, raw_response) VALUES (:v1, :v2, :v3)"
    );
    let (guarded, _) = store_response_sql("responses", &["id", "input", "tenant"], Some("tenant"));
    assert_eq!(
        guarded,
        "MERGE INTO responses t USING (SELECT :v1 AS id FROM dual) s ON (t.id = s.id) \
             WHEN MATCHED THEN UPDATE SET t.input = :v2, t.tenant = :v3 \
             WHERE (t.tenant = :v3 OR (t.tenant IS NULL AND :v3 IS NULL)) \
             WHEN NOT MATCHED THEN INSERT (id, input, tenant) VALUES (:v1, :v2, :v3)"
    );
    assert_eq!(
        binds,
        ["v1", "v2", "v3"],
        "one bind per column, in the columns' order"
    );
    let source = &sql[sql.find("USING (").unwrap()..sql.find(") s ON").unwrap()];
    assert!(
        !source.contains(":v2") && !source.contains(":v3"),
        "{source}"
    );
    let (sql, binds) = store_response_sql("r", &["id"], None);
    assert_eq!(
        sql,
        "MERGE INTO r t USING (SELECT :v1 AS id FROM dual) s ON (t.id = s.id) \
             WHEN NOT MATCHED THEN INSERT (id) VALUES (:v1)"
    );
    assert_eq!(binds, ["v1"]);
}

fn shaped_schema() -> SchemaConfig {
    let mut schema = SchemaConfig {
        owner: Some("app".to_string()),
        ..SchemaConfig::default()
    };
    let s = &mut schema.responses;
    s.columns
        .insert("input".to_string(), "input_json".to_string());
    s.skip_columns.insert("model".to_string());
    for (name, default_value) in [
        ("region", Some(serde_json::json!("eu"))),
        ("audit_ref", None),
    ] {
        s.extra_columns.insert(
            name.to_string(),
            crate::schema::ColumnDef {
                sql_type: "VARCHAR2(64)".to_string(),
                default_value,
            },
        );
    }
    schema
}

#[test]
fn the_store_statement_built_once_is_the_statement_of_every_row() {
    let row = ResponseRow::new(StoredResponse {
        id: ResponseId("resp_1".to_string()),
        previous_response_id: None,
        input: serde_json::json!([]),
        created_at: Utc::now(),
        safety_identifier: Some("user".to_string()),
        model: Some("m".to_string()),
        conversation_id: None,
        raw_response: serde_json::json!({"id": "resp_1"}),
        tenant: None,
    })
    .expect("the JSON fields serialize");
    let hooks: [HashMap<String, Value>; 4] = [
        HashMap::new(),
        HashMap::from([("region".to_string(), serde_json::json!("us"))]),
        HashMap::from([("region".to_string(), Value::Null)]),
        HashMap::from([("unconfigured".to_string(), serde_json::json!("x"))]),
    ];
    for schema in [SchemaConfig::default(), shaped_schema()] {
        let built = response_store_statement(&schema);
        let s = &schema.responses;
        let table = s.qualified_table(schema.owner.as_deref());
        for hook in &hooks {
            let extras = resolve_extra_column_values(s, hook);
            let (columns, params) = row.columns_and_binds(s, &extras);
            let tenant = (!s.is_skipped("tenant")).then(|| s.col("tenant"));
            let (sql, binds) = store_response_sql(&table, &columns, tenant);
            assert_eq!(built.sql, sql, "the text under {hook:?}");
            assert_eq!(built.binds, binds, "the bind names under {hook:?}");
            assert_eq!(params.len(), built.binds.len(), "the values under {hook:?}");
        }
    }
    let shaped = response_store_statement(&shaped_schema());
    assert!(
        shaped.sql.contains("t.input_json = :v3")
            && shaped.sql.contains("tenant, audit_ref, region) VALUES")
            && !shaped.sql.contains("model"),
        "the renamed column, the extra columns in sorted order, no skipped field: {}",
        shaped.sql
    );
}

#[test]
fn a_store_reads_the_statement_the_storage_built_once() {
    let store = OracleStore::new(&OracleConfig {
        wallet_path: None,
        connect_descriptor: "tcps://127.0.0.1:1/s".to_string(),
        external_auth: false,
        username: "u".to_string(),
        password: "s3cr3t".to_string(),
        pool_min: OracleConfig::default_pool_min(),
        pool_max: 1,
        pool_timeout_secs: OracleConfig::default_pool_timeout_secs(),
        op_timeout_secs: 1,
        schema: None,
    })
    .expect("a store is made without a contact");
    let before = merge_texts_built();
    let storage = OracleResponseStorage::new(store);
    let first = storage.store_statement();
    let second = storage.clone().store_statement();
    assert_eq!(
        merge_texts_built() - before,
        1,
        "the constructor builds the text once and a read builds none"
    );
    assert!(
        Arc::ptr_eq(&first, &second),
        "every read shares the one statement"
    );
}

#[test]
fn a_schema_without_the_object_column_has_no_open_condition() {
    let mut s = TableConfig::with_table("responses");
    s.columns
        .insert("raw_response".to_string(), "payload".to_string());
    assert_eq!(
        oracle_open_predicate_for(&s).as_deref(),
        Some(oracle_open_predicate("payload").as_str()),
        "the mapped column is checked"
    );
    s.skip_columns.insert("raw_response".to_string());
    assert_eq!(
        oracle_open_predicate_for(&s),
        None,
        "no object column: the conditional store is a plain update"
    );
}

fn oracle_config_with_schema(schema: Option<SchemaConfig>) -> OracleConfig {
    OracleConfig {
        wallet_path: None,
        connect_descriptor: "tcps://127.0.0.1:1/s".to_string(),
        external_auth: false,
        username: "u".to_string(),
        password: "s3cr3t".to_string(),
        pool_min: OracleConfig::default_pool_min(),
        pool_max: 1,
        pool_timeout_secs: OracleConfig::default_pool_timeout_secs(),
        op_timeout_secs: 1,
        schema,
    }
}

#[test]
fn oracle_store_rejects_case_colliding_extra_columns() {
    for table in [
        "conversations",
        "responses",
        "conversation_items",
        "conversation_item_links",
    ] {
        let mut schema = SchemaConfig::default();
        let tc = match table {
            "conversations" => &mut schema.conversations,
            "responses" => &mut schema.responses,
            "conversation_items" => &mut schema.conversation_items,
            _ => &mut schema.conversation_item_links,
        };
        tc.extra_columns.insert(
            "tenant_id".to_string(),
            crate::schema::ColumnDef {
                sql_type: "VARCHAR2(64)".to_string(),
                default_value: Some(serde_json::json!("a")),
            },
        );
        tc.extra_columns.insert(
            "Tenant_Id".to_string(),
            crate::schema::ColumnDef {
                sql_type: "VARCHAR2(128)".to_string(),
                default_value: Some(serde_json::json!("b")),
            },
        );

        let err = OracleStore::new(&oracle_config_with_schema(Some(schema)))
            .err()
            .expect("OracleStore::new must reject case-colliding extra_columns");
        assert!(
            err.contains(&format!("{table}.extra_columns"))
                && err.contains("case-insensitive collision"),
            "unexpected error for {table}: {err}"
        );
    }

    let mut invalid_table = SchemaConfig::default();
    invalid_table.conversations.table = "bad;table".to_string();
    let err = OracleStore::new(&oracle_config_with_schema(Some(invalid_table)))
        .err()
        .expect("OracleStore::new must reject an invalid table name");
    assert!(
        err.contains("'bad;table'"),
        "validation should run on the config as written before uppercasing: {err}"
    );
}

#[test]
fn oracle_store_uppercases_valid_distinct_schema_names() {
    let mut schema = SchemaConfig::default();
    schema.conversations.table = "my_convos".to_string();
    schema
        .conversations
        .columns
        .insert("id".to_string(), "conv_id".to_string());
    schema
        .conversations
        .skip_columns
        .insert("metadata".to_string());
    schema.conversations.extra_columns.insert(
        "tenant_id".to_string(),
        crate::schema::ColumnDef {
            sql_type: "VARCHAR2(64)".to_string(),
            default_value: Some(serde_json::json!("default-tenant")),
        },
    );
    schema.conversations.extra_columns.insert(
        "Audit_Ref".to_string(),
        crate::schema::ColumnDef {
            sql_type: "VARCHAR2(128)".to_string(),
            default_value: None,
        },
    );

    let store = OracleStore::new(&oracle_config_with_schema(Some(schema)))
        .expect("valid distinct schema names should succeed");
    let conv = &store.schema.conversations;
    assert_eq!(conv.table, "MY_CONVOS");
    assert_eq!(conv.col("id"), "CONV_ID");
    assert!(conv.is_skipped("metadata"));
    assert_eq!(conv.extra_columns.len(), 2);
    assert_eq!(
        conv.extra_columns.get("TENANT_ID"),
        Some(&crate::schema::ColumnDef {
            sql_type: "VARCHAR2(64)".to_string(),
            default_value: Some(serde_json::json!("default-tenant")),
        })
    );
    assert_eq!(
        conv.extra_columns.get("AUDIT_REF"),
        Some(&crate::schema::ColumnDef {
            sql_type: "VARCHAR2(128)".to_string(),
            default_value: None,
        })
    );
    assert!(!conv.extra_columns.contains_key("tenant_id"));
    assert!(!conv.extra_columns.contains_key("Audit_Ref"));
}
