//! Bind and decode native `json`/`jsonb` as `serde_json::Value`. Postgres infers parameter
//! types from target columns and `tokio-postgres` rejects `String` for JSON. Use `try_get`
//! so JSON decoding errors from malformed data or schema drift do not panic the request task.

use std::{str::FromStr, sync::Arc, time::Duration};

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use deadpool_postgres::{ClientWrapper, Manager, ManagerConfig, Pool, RecyclingMethod, Runtime};
use serde_json::Value;
use tokio_postgres::{error::SqlState, types::ToSql, IsolationLevel, NoTls, Row, Statement};

use crate::{
    common::{
        bound_count, build_response_select_base, describe_error, extra_column_defs,
        resolve_extra_column_values,
    },
    config::PostgresConfig,
    context::current_extra_columns,
    core::{
        id_held_by_another_record, make_item_id, sql_string_list, unmoved_store_outcome,
        ConditionalStore, Conversation, ConversationId, ConversationItem, ConversationItemId,
        ConversationItemResult, ConversationItemStorage, ConversationItemStorageError,
        ConversationMetadata, ConversationResult, ConversationStorage, ConversationStorageError,
        ListParams, NewConversation, NewConversationItem, ResponseId, ResponseResult,
        ResponseStorage, ResponseStorageError, SortOrder, StoredResponse,
        TERMINAL_RESPONSE_STATUSES,
    },
    factory::StoreContactError,
    postgres_migrations::POSTGRES_HISTORY_MIGRATIONS,
    schema::{SchemaConfig, TableConfig},
    versioning::{
        postgres_create_versions_table, postgres_current_version, postgres_table_exists,
        postgres_table_exists_sql, run_postgres_migrations, schema_ahead_check,
        stamp_postgres_versions, POSTGRES_SCHEMA_LOCK_ID, VERSIONS_TABLE,
    },
};

pub(crate) struct PostgresStore {
    pool: Pool,
    pub(crate) schema: Arc<SchemaConfig>,
}

impl PostgresStore {
    pub fn new(config: PostgresConfig) -> Result<Self, String> {
        let schema = config.schema.clone().unwrap_or_default();
        schema.validate()?;
        let schema = Arc::new(schema);

        let mut pg_config = tokio_postgres::Config::from_str(config.db_url.as_str())
            .map_err(|e| format!("Invalid PostgreSQL connection URL: {e}"))?;
        // Pool wait, creation, recycling and connection timeouts allow twice the wrapper
        // limit for cleanup. An explicit URL `connect_timeout` takes precedence for connects.
        let backstop = config.op_timeout().saturating_mul(2);
        if pg_config.get_connect_timeout().is_none() {
            pg_config.connect_timeout(backstop);
        }
        let mgr_config = ManagerConfig {
            recycling_method: RecyclingMethod::Fast,
        };
        let mgr = Manager::from_config(pg_config, NoTls, mgr_config);
        let pool = Pool::builder(mgr)
            .max_size(config.pool_max)
            .wait_timeout(Some(backstop))
            .create_timeout(Some(backstop))
            .recycle_timeout(Some(backstop))
            .runtime(Runtime::Tokio1)
            .build()
            .map_err(|e| format!("Failed to build PostgreSQL connection pool: {e}"))?;

        Ok(Self { pool, schema })
    }

    /// The startup deadline covers both connecting and getting a reply.
    pub(crate) async fn contact(&self, bound: Duration) -> Result<(), StoreContactError> {
        let round_trip = async {
            let client = self.pool.get().await.map_err(|e| describe_error(&e))?;
            client
                .simple_query("SELECT 1")
                .await
                .map_err(|e| describe_error(&e))?;
            Ok::<(), String>(())
        };
        match tokio::time::timeout(bound, round_trip).await {
            Ok(Ok(())) => Ok(()),
            Ok(Err(cause)) => Err(StoreContactError::Failed(cause)),
            Err(_elapsed) => Err(StoreContactError::NoAnswer),
        }
    }

    /// Serialize schema setup per database with one transaction under the advisory lock.
    /// After creating the versions table, reject newer schemas unless the configured version
    /// permits them. Check before touching history tables.
    /// If the responses table was absent, create missing tables at the latest version and stamp
    /// all migrations without requiring `auto_migrate`. Otherwise migrations above both the
    /// recorded and configured versions require `auto_migrate`. Build links and safety indexes
    /// last so migrations can acquire locks and add columns first. An operator-declared current
    /// schema missing the safety column can start without its index.
    pub(crate) async fn bootstrap(&self) -> Result<(), String> {
        let mut client = self.pool.get().await.map_err(|e| {
            format!(
                "failed to get a connection for the schema bootstrap: {}",
                describe_error(&e)
            )
        })?;
        // READ COMMITTED takes the version snapshot after the lock wait. REPEATABLE READ
        // could retain the pre-wait snapshot, miss a concurrent bootstrap's committed
        // versions and cause a refusal or duplicate migration.
        let mut tx = client
            .build_transaction()
            .isolation_level(IsolationLevel::ReadCommitted)
            .start()
            .await
            .map_err(|e| {
                format!(
                    "failed to begin the schema bootstrap: {}",
                    describe_error(&e)
                )
            })?;
        tx.execute(
            "SELECT pg_advisory_xact_lock($1)",
            &[&POSTGRES_SCHEMA_LOCK_ID],
        )
        .await
        .map_err(|e| format!("failed to acquire the schema lock: {}", describe_error(&e)))?;
        tx.batch_execute(&postgres_create_versions_table())
            .await
            .map_err(|e| {
                format!(
                    "failed to create {VERSIONS_TABLE} table: {}",
                    describe_error(&e)
                )
            })?;

        let schema = &self.schema;
        // A newer migration may have renamed or dropped the responses table. Checking
        // freshness first could recreate it with the wrong schema.
        let current = postgres_current_version(&*tx).await?;
        schema_ahead_check(
            "postgres",
            current,
            &POSTGRES_HISTORY_MIGRATIONS,
            schema.version,
        )?;
        let responses_table = schema.responses.qualified_table(schema.owner.as_deref());
        let fresh = !postgres_table_exists(&tx, &responses_table).await?;
        for ddl in [
            PostgresConversationStorage::table_ddl(schema),
            PostgresConversationItemStorage::table_ddl(schema),
            PostgresResponseStorage::table_ddl(schema),
        ] {
            tx.batch_execute(&ddl).await.map_err(|e| {
                format!(
                    "failed to create the history tables: {}",
                    describe_error(&e)
                )
            })?;
        }

        if fresh {
            stamp_postgres_versions(&tx, &POSTGRES_HISTORY_MIGRATIONS).await?;
            tracing::info!(
                schema_version = POSTGRES_HISTORY_MIGRATIONS.last().map_or(0, |m| m.version),
                "fresh database: history tables created at the latest schema version"
            );
            // Build this index only on a new, empty table. On a populated table the share lock
            // would block other gateways' writes and delay schema lock waiters. Operators can
            // build it concurrently on existing tables. Without it the sweep scans.
            if let Some(index_ddl) = PostgresResponseStorage::unstored_index_ddl(schema) {
                let index = tx.savepoint("unstored_index").await.map_err(|e| {
                    format!(
                        "failed to open the unstored index savepoint: {}",
                        describe_error(&e)
                    )
                })?;
                match index.batch_execute(&index_ddl).await {
                    Ok(()) => index.commit().await.map_err(|e| {
                        format!(
                            "failed to release the unstored index savepoint: {}",
                            describe_error(&e)
                        )
                    })?,
                    Err(e) => {
                        tracing::warn!(
                            "unstored response index not created (the sweep of unstored background records scans the table): {}",
                            describe_error(&e)
                        );
                        index.rollback().await.map_err(|e| {
                            format!(
                                "failed to roll back the unstored index savepoint: {}",
                                describe_error(&e)
                            )
                        })?;
                    }
                }
            }
        } else {
            run_postgres_migrations(
                &tx,
                schema,
                &POSTGRES_HISTORY_MIGRATIONS,
                schema.version,
                schema.auto_migrate,
            )
            .await?;
        }

        // Check the catalog first. Even IF NOT EXISTS takes a share lock before discovering
        // an existing index. If it waits behind a write or concurrent drop, later writes
        // queue behind it.
        let links_index = PostgresConversationItemStorage::links_index_name(schema);
        if !postgres_index_exists(&tx, &links_index).await? {
            tx.batch_execute(&PostgresConversationItemStorage::index_ddl(schema))
                .await
                .map_err(|e| {
                    format!(
                        "failed to create the conversation item links index: {}",
                        describe_error(&e)
                    )
                })?;
        }
        let safety_index = PostgresResponseStorage::safety_index_name(schema);
        if let Some(index_ddl) = PostgresResponseStorage::index_ddl(schema) {
            if !postgres_index_exists(&tx, &safety_index).await? {
                let index = tx.savepoint("response_index").await.map_err(|e| {
                    format!("failed to open the index savepoint: {}", describe_error(&e))
                })?;
                match index.batch_execute(&index_ddl).await {
                    Ok(()) => index.commit().await.map_err(|e| {
                        format!(
                            "failed to release the index savepoint: {}",
                            describe_error(&e)
                        )
                    })?,
                    Err(e) => {
                        tracing::warn!(
                            "response index not created (the safety_identifier column may be missing): {}",
                            describe_error(&e)
                        );
                        index.rollback().await.map_err(|e| {
                            format!(
                                "failed to roll back the index savepoint: {}",
                                describe_error(&e)
                            )
                        })?;
                    }
                }
            }
        }

        tx.commit().await.map_err(|e| {
            format!(
                "failed to commit the schema bootstrap: {}",
                describe_error(&e)
            )
        })?;

        self.drop_legacy_unstored_index(&client).await
    }

    /// Drop the `::jsonb` index if present, valid or not. Its cast can reject writes
    /// containing `\u0000`. Run CONCURRENTLY after commit, outside a transaction block,
    /// to wait for active transactions without queuing reads or writes behind the
    /// ACCESS EXCLUSIVE lock of a plain drop.
    async fn drop_legacy_unstored_index(
        &self,
        client: &tokio_postgres::Client,
    ) -> Result<(), String> {
        let index = PostgresResponseStorage::legacy_unstored_index_name(&self.schema);
        let present: bool = client
            .query_one(postgres_table_exists_sql(), &[&index])
            .await
            .map_err(|e| {
                format!(
                    "failed to check for the earlier unstored response index: {}",
                    describe_error(&e)
                )
            })?
            .get(0);
        if !present {
            return Ok(());
        }
        tracing::info!(
            index = %index,
            "dropping the earlier unstored response index concurrently (the drop waits for the transactions using the table to end, and blocks none)"
        );
        client
            .batch_execute(&PostgresResponseStorage::legacy_unstored_index_drop_ddl(
                &self.schema,
            ))
            .await
            .map_err(|e| {
                format!(
                    "failed to drop the earlier unstored response index: {}",
                    describe_error(&e)
                )
            })
    }
}

/// `to_regclass` resolves indexes as well as tables. Include the owner when configured.
async fn postgres_index_exists(
    tx: &tokio_postgres::Transaction<'_>,
    index: &str,
) -> Result<bool, String> {
    let row = tx
        .query_one(postgres_table_exists_sql(), &[&index])
        .await
        .map_err(|e| {
            format!(
                "failed to check for the {index} index: {}",
                describe_error(&e)
            )
        })?;
    Ok(row.get(0))
}

impl Clone for PostgresStore {
    fn clone(&self) -> Self {
        Self {
            pool: self.pool.clone(),
            schema: self.schema.clone(),
        }
    }
}

/// Caching per connection saves a parse round trip, but fast recycling checks only that
/// the connection is open. A result type change during migration (`0A000` from plan
/// revalidation only) or server deallocation (`26000`) can leave a stale cache entry.
/// Other `0A000` errors must pass through.
fn is_stale_statement(error: &tokio_postgres::Error) -> bool {
    error
        .as_db_error()
        .is_some_and(|db| is_stale_statement_state(db.code(), db.routine()))
}

/// Use the locale-independent routine name because server messages can be translated.
const CACHED_PLAN_REVALIDATION: &str = "RevalidateCachedQuery";

fn is_stale_statement_state(code: &SqlState, routine: Option<&str>) -> bool {
    *code == SqlState::INVALID_SQL_STATEMENT_NAME
        || (*code == SqlState::FEATURE_NOT_SUPPORTED && routine == Some(CACHED_PLAN_REVALIDATION))
}

/// Outside a transaction, prepare again and retry once on a stale statement. The server
/// closes the old statement when its last handle drops.
async fn fresh_statement(
    client: &ClientWrapper,
    sql: &str,
) -> Result<Statement, tokio_postgres::Error> {
    drop(client.statement_cache.remove(sql, &[]));
    client.prepare_cached(sql).await
}

async fn query_cached(
    client: &ClientWrapper,
    sql: &str,
    params: &[&(dyn ToSql + Sync)],
) -> Result<Vec<Row>, tokio_postgres::Error> {
    let statement = client.prepare_cached(sql).await?;
    match client.query(&statement, params).await {
        Err(error) if is_stale_statement(&error) => {
            let statement = fresh_statement(client, sql).await?;
            client.query(&statement, params).await
        }
        result => result,
    }
}

async fn query_one_cached(
    client: &ClientWrapper,
    sql: &str,
    params: &[&(dyn ToSql + Sync)],
) -> Result<Row, tokio_postgres::Error> {
    let statement = client.prepare_cached(sql).await?;
    match client.query_one(&statement, params).await {
        Err(error) if is_stale_statement(&error) => {
            let statement = fresh_statement(client, sql).await?;
            client.query_one(&statement, params).await
        }
        result => result,
    }
}

async fn execute_cached(
    client: &ClientWrapper,
    sql: &str,
    params: &[&(dyn ToSql + Sync)],
) -> Result<u64, tokio_postgres::Error> {
    let statement = client.prepare_cached(sql).await?;
    match client.execute(&statement, params).await {
        Err(error) if is_stale_statement(&error) => {
            let statement = fresh_statement(client, sql).await?;
            client.execute(&statement, params).await
        }
        result => result,
    }
}

/// Report only the JSON type in logs and API errors. Metadata may contain secrets or personal data.
fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

pub(super) struct PostgresConversationStorage {
    store: PostgresStore,
}

impl PostgresConversationStorage {
    pub fn new(store: PostgresStore) -> Self {
        Self { store }
    }

    async fn client(&self) -> Result<deadpool_postgres::Client, ConversationStorageError> {
        self.store
            .pool
            .get()
            .await
            .map_err(|e| ConversationStorageError::pool_unavailable(&e))
    }

    pub(crate) fn table_ddl(schema: &SchemaConfig) -> String {
        let s = &schema.conversations;
        let table = s.qualified_table(schema.owner.as_deref());

        let mut col_defs = vec![format!("{} VARCHAR(64) PRIMARY KEY", s.col("id"))];
        if !s.is_skipped("created_at") {
            col_defs.push(format!("{} TIMESTAMPTZ", s.col("created_at")));
        }
        if !s.is_skipped("metadata") {
            col_defs.push(format!("{} JSON", s.col("metadata")));
        }
        if !s.is_skipped("tenant") {
            col_defs.push(format!("{} VARCHAR(255)", s.col("tenant")));
        }
        col_defs.extend(extra_column_defs(s));

        format!(
            "CREATE TABLE IF NOT EXISTS {table} ({});",
            col_defs.join(", ")
        )
    }

    fn parse_metadata(
        metadata: Option<Value>,
    ) -> Result<Option<ConversationMetadata>, ConversationStorageError> {
        match metadata {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Object(map)) => Ok(Some(map)),
            Some(other) => Err(ConversationStorageError::StorageError(format!(
                "expected JSON object for conversation metadata, got JSON {}",
                json_type_name(&other)
            ))),
        }
    }

    fn row_columns(s: &TableConfig) -> Vec<String> {
        let mut columns = vec![s.col("id").to_string()];
        for name in ["created_at", "metadata", "tenant"] {
            if !s.is_skipped(name) {
                columns.push(s.col(name).to_string());
            }
        }
        columns
    }

    /// The conversation a row read with [`Self::row_columns`] holds.
    fn conversation_from_row(
        s: &TableConfig,
        row: &Row,
    ) -> Result<Conversation, ConversationStorageError> {
        let id_str: String = row.get(s.col("id"));
        let created_at: DateTime<Utc> = if s.is_skipped("created_at") {
            Utc::now()
        } else {
            row.get(s.col("created_at"))
        };
        let metadata_json: Option<Value> = if s.is_skipped("metadata") {
            None
        } else {
            row.try_get(s.col("metadata")).map_err(|e| {
                ConversationStorageError::StorageError(format!(
                    "failed to decode metadata column: {e}"
                ))
            })?
        };
        let metadata = Self::parse_metadata(metadata_json)?;
        let tenant: Option<String> = if s.is_skipped("tenant") {
            None
        } else {
            row.get(s.col("tenant"))
        };
        Ok(Conversation::with_parts(
            ConversationId(id_str),
            created_at,
            metadata,
            tenant,
        ))
    }
}

#[async_trait]
impl ConversationStorage for PostgresConversationStorage {
    async fn create_conversation(
        &self,
        input: NewConversation,
    ) -> Result<Conversation, ConversationStorageError> {
        let conversation = Conversation::new(input);
        let id_str = conversation.id.0.as_str();
        let created_at: DateTime<Utc> = conversation.created_at;
        let metadata_value: Option<Value> = conversation.metadata.clone().map(Value::Object);

        let s = &self.store.schema.conversations;
        let table = s.qualified_table(self.store.schema.owner.as_deref());

        let mut col_names: Vec<&str> = vec![s.col("id")];
        let mut params: Vec<&(dyn ToSql + Sync)> = vec![&id_str];
        if !s.is_skipped("created_at") {
            col_names.push(s.col("created_at"));
            params.push(&created_at);
        }
        if !s.is_skipped("metadata") {
            col_names.push(s.col("metadata"));
            params.push(&metadata_value);
        }
        if !s.is_skipped("tenant") {
            col_names.push(s.col("tenant"));
            params.push(&conversation.tenant);
        }

        let hook_extra = current_extra_columns().unwrap_or_default();
        let extra_cols: Vec<(&str, Option<String>)> = resolve_extra_column_values(s, &hook_extra);
        for (name, val) in &extra_cols {
            col_names.push(*name);
            params.push(val);
        }

        let sql = insert_sql(&table, &col_names);

        let client = self.client().await?;
        execute_cached(&client, &sql, &params)
            .await
            .map_err(ConversationStorageError::from_pg)?;
        Ok(conversation)
    }

    async fn get_conversation(
        &self,
        id: &ConversationId,
    ) -> Result<Option<Conversation>, ConversationStorageError> {
        let s = &self.store.schema.conversations;
        let table = s.qualified_table(self.store.schema.owner.as_deref());
        let col_id = s.col("id");
        let sql = format!(
            "SELECT {} FROM {table} WHERE {col_id} = $1",
            Self::row_columns(s).join(", ")
        );

        let client = self.client().await?;
        let rows = query_cached(&client, &sql, &[&id.0.as_str()])
            .await
            .map_err(ConversationStorageError::from_pg)?;
        match rows.first() {
            Some(row) => Self::conversation_from_row(s, row).map(Some),
            None => Ok(None),
        }
    }

    async fn update_conversation(
        &self,
        id: &ConversationId,
        metadata: Option<ConversationMetadata>,
    ) -> Result<Option<Conversation>, ConversationStorageError> {
        let s = &self.store.schema.conversations;
        if s.is_skipped("metadata") {
            // If the row exists, return the caller's metadata without persisting it.
            return Ok(self
                .get_conversation(id)
                .await?
                .map(|current| Conversation {
                    metadata,
                    ..current
                }));
        }
        let table = s.qualified_table(self.store.schema.owner.as_deref());
        let col_id = s.col("id");
        let col_meta = s.col("metadata");
        // RETURNING includes creation time and tenant when configured. No row means no match.
        let sql = format!(
            "UPDATE {table} SET {col_meta} = $1 WHERE {col_id} = $2 RETURNING {}",
            Self::row_columns(s).join(", ")
        );

        let metadata_value: Option<Value> = metadata.map(Value::Object);
        let client = self.client().await?;
        let rows = query_cached(&client, &sql, &[&metadata_value, &id.0.as_str()])
            .await
            .map_err(ConversationStorageError::from_pg)?;
        match rows.first() {
            Some(row) => Self::conversation_from_row(s, row).map(Some),
            None => Ok(None),
        }
    }

    async fn delete_conversation(&self, id: &ConversationId) -> ConversationResult<bool> {
        let s = &self.store.schema.conversations;
        let table = s.qualified_table(self.store.schema.owner.as_deref());
        let col_id = s.col("id");

        let client = self.client().await?;
        let rows_deleted = execute_cached(
            &client,
            &format!("DELETE FROM {table} WHERE {col_id} = $1"),
            &[&id.0.as_str()],
        )
        .await
        .map_err(ConversationStorageError::from_pg)?;
        Ok(rows_deleted > 0)
    }
}

pub(super) struct PostgresConversationItemStorage {
    store: PostgresStore,
}

impl PostgresConversationItemStorage {
    pub fn new(store: PostgresStore) -> Self {
        Self { store }
    }

    async fn client(&self) -> Result<deadpool_postgres::Client, ConversationItemStorageError> {
        self.store
            .pool
            .get()
            .await
            .map_err(|e| ConversationItemStorageError::pool_unavailable(&e))
    }

    pub(crate) fn table_ddl(schema: &SchemaConfig) -> String {
        let si = &schema.conversation_items;
        let sl = &schema.conversation_item_links;
        let items_table = si.qualified_table(schema.owner.as_deref());
        let links_table = sl.qualified_table(schema.owner.as_deref());

        let mut item_col_defs = vec![format!("{} VARCHAR(64) PRIMARY KEY", si.col("id"))];
        let item_core_cols: [(&str, &str); 7] = [
            ("response_id", "VARCHAR(64)"),
            ("item_type", "VARCHAR(32) NOT NULL"),
            ("role", "VARCHAR(32)"),
            ("content", "JSON"),
            ("status", "VARCHAR(32)"),
            ("created_at", "TIMESTAMPTZ"),
            ("tenant", "VARCHAR(255)"),
        ];
        for (logical, sql_type) in &item_core_cols {
            if !si.is_skipped(logical) {
                item_col_defs.push(format!("{} {sql_type}", si.col(logical)));
            }
        }
        item_col_defs.extend(extra_column_defs(si));

        let col_conv_id = sl.col("conversation_id");
        let col_item_id = sl.col("item_id");
        let col_added_at = sl.col("added_at");

        let mut link_col_defs = vec![
            format!("{col_conv_id} VARCHAR(64)"),
            format!("{col_item_id} VARCHAR(64) NOT NULL"),
            format!("{col_added_at} TIMESTAMPTZ"),
        ];
        link_col_defs.extend(extra_column_defs(sl));
        link_col_defs.push(format!(
            "CONSTRAINT pk_conv_item_link PRIMARY KEY ({col_conv_id}, {col_item_id})"
        ));

        format!(
            "CREATE TABLE IF NOT EXISTS {items_table} ({});\n\
             CREATE TABLE IF NOT EXISTS {links_table} ({});",
            item_col_defs.join(", "),
            link_col_defs.join(", "),
        )
    }

    pub(crate) fn index_ddl(schema: &SchemaConfig) -> String {
        let sl = &schema.conversation_item_links;
        let links_table = sl.qualified_table(schema.owner.as_deref());
        format!(
            "CREATE INDEX IF NOT EXISTS {LINKS_INDEX} ON {links_table} ({}, {});",
            sl.col("conversation_id"),
            sl.col("added_at")
        )
    }

    pub(crate) fn links_index_name(schema: &SchemaConfig) -> String {
        qualified_index(schema, LINKS_INDEX)
    }
}

#[async_trait]
impl ConversationItemStorage for PostgresConversationItemStorage {
    async fn create_item(
        &self,
        item: NewConversationItem,
    ) -> Result<ConversationItem, ConversationItemStorageError> {
        let NewConversationItem {
            id: opt_id,
            response_id,
            item_type,
            role,
            content,
            status,
            tenant,
        } = item;
        let id = opt_id.unwrap_or_else(|| make_item_id(&item_type));
        let created_at = Utc::now();

        let si = &self.store.schema.conversation_items;
        let table = si.qualified_table(self.store.schema.owner.as_deref());

        let mut col_names: Vec<&str> = vec![si.col("id")];
        let mut params: Vec<&(dyn ToSql + Sync)> = vec![&id.0];
        if !si.is_skipped("response_id") {
            col_names.push(si.col("response_id"));
            params.push(&response_id);
        }
        if !si.is_skipped("item_type") {
            col_names.push(si.col("item_type"));
            params.push(&item_type);
        }
        if !si.is_skipped("role") {
            col_names.push(si.col("role"));
            params.push(&role);
        }
        if !si.is_skipped("content") {
            col_names.push(si.col("content"));
            params.push(&content);
        }
        if !si.is_skipped("status") {
            col_names.push(si.col("status"));
            params.push(&status);
        }
        if !si.is_skipped("created_at") {
            col_names.push(si.col("created_at"));
            params.push(&created_at);
        }
        if !si.is_skipped("tenant") {
            col_names.push(si.col("tenant"));
            params.push(&tenant);
        }

        let hook_extra = current_extra_columns().unwrap_or_default();
        let extra_cols: Vec<(&str, Option<String>)> = resolve_extra_column_values(si, &hook_extra);
        for (name, val) in &extra_cols {
            col_names.push(*name);
            params.push(val);
        }

        let sql = insert_if_absent_sql(&table, &col_names);

        let client = self.client().await?;
        let inserted = execute_cached(&client, &sql, &params)
            .await
            .map_err(ConversationItemStorageError::from_pg)?;
        drop(client);
        if inserted == 0 {
            return self.get_item(&id).await?.ok_or_else(|| {
                ConversationItemStorageError::StorageError(format!(
                    "item {} was not stored: the insert was refused by a unique constraint other than the id's",
                    id.0
                ))
            });
        }
        Ok(ConversationItem {
            id,
            response_id,
            item_type,
            role,
            content,
            status,
            created_at,
            tenant,
        })
    }

    async fn link_item(
        &self,
        conversation_id: &ConversationId,
        item_id: &ConversationItemId,
        added_at: DateTime<Utc>,
    ) -> ConversationItemResult<()> {
        let sl = &self.store.schema.conversation_item_links;
        let table = sl.qualified_table(self.store.schema.owner.as_deref());

        let mut col_names: Vec<&str> = vec![
            sl.col("conversation_id"),
            sl.col("item_id"),
            sl.col("added_at"),
        ];
        let mut params: Vec<&(dyn ToSql + Sync)> = vec![&conversation_id.0, &item_id.0, &added_at];

        let hook_extra = current_extra_columns().unwrap_or_default();
        let extra_cols: Vec<(&str, Option<String>)> = resolve_extra_column_values(sl, &hook_extra);
        for (name, val) in &extra_cols {
            col_names.push(*name);
            params.push(val);
        }

        let sql = link_sql(&table, &col_names);

        let client = self.client().await?;
        execute_cached(&client, &sql, &params)
            .await
            .map_err(ConversationItemStorageError::from_pg)?;
        Ok(())
    }

    async fn list_items(
        &self,
        conversation_id: &ConversationId,
        params: ListParams,
    ) -> ConversationItemResult<Vec<ConversationItem>> {
        let schema = &self.store.schema;
        let si = &schema.conversation_items;
        let sl = &schema.conversation_item_links;
        let items_table = si.qualified_table(schema.owner.as_deref());
        let links_table = sl.qualified_table(schema.owner.as_deref());

        let l_conv_id = sl.col("conversation_id");
        let l_item_id = sl.col("item_id");
        let l_added_at = sl.col("added_at");
        let i_id = si.col("id");

        let cid = conversation_id.0.as_str();
        let limit: i64 = bound_count(params.limit);
        let order_desc = matches!(params.order, SortOrder::Desc);

        let after_key: Option<(DateTime<Utc>, String)> = if let Some(ref aid) = params.after {
            let client = self.client().await?;
            let cursor_sql = format!(
                "SELECT {l_added_at} FROM {links_table} WHERE {l_conv_id} = $1 AND {l_item_id} = $2"
            );
            let rows = query_cached(&client, &cursor_sql, &[&cid, &aid.as_str()])
                .await
                .map_err(ConversationItemStorageError::from_pg)?;
            if rows.is_empty() {
                None
            } else {
                let row = &rows[0];
                let ts: DateTime<Utc> = row.get(0);
                Some((ts, aid.clone()))
            }
        } else {
            None
        };

        let mut select_cols = vec![format!("i.{}", si.col("id"))];
        for field in &[
            "response_id",
            "item_type",
            "role",
            "content",
            "status",
            "created_at",
            "tenant",
        ] {
            if !si.is_skipped(field) {
                select_cols.push(format!("i.{}", si.col(field)));
            }
        }

        let mut sql = format!(
            "SELECT {} FROM {links_table} l JOIN {items_table} i ON i.{i_id} = l.{l_item_id} \
             WHERE l.{l_conv_id} = $1",
            select_cols.join(", "),
        );

        if let Some((_ts, _iid)) = &after_key {
            if order_desc {
                sql.push_str(&format!(
                    " AND (l.{l_added_at} < $2 OR (l.{l_added_at} = $2 AND l.{l_item_id} < $3))"
                ));
            } else {
                sql.push_str(&format!(
                    " AND (l.{l_added_at} > $2 OR (l.{l_added_at} = $2 AND l.{l_item_id} > $3))"
                ));
            }
        }
        if order_desc {
            sql.push_str(&format!(
                " ORDER BY l.{l_added_at} DESC, l.{l_item_id} DESC"
            ));
        } else {
            sql.push_str(&format!(" ORDER BY l.{l_added_at} ASC, l.{l_item_id} ASC"));
        }
        if after_key.is_some() {
            sql.push_str(" LIMIT $4");
        } else {
            sql.push_str(" LIMIT $2");
        }

        let client = self.client().await?;
        let rows = if let Some((ts, iid)) = &after_key {
            query_cached(&client, &sql, &[&cid, ts, iid, &limit])
                .await
                .map_err(ConversationItemStorageError::from_pg)?
        } else {
            query_cached(&client, &sql, &[&cid, &limit])
                .await
                .map_err(ConversationItemStorageError::from_pg)?
        };

        let mut out = Vec::new();
        for row in rows {
            out.push(build_item_from_row(&row, si)?);
        }
        Ok(out)
    }

    async fn get_item(
        &self,
        item_id: &ConversationItemId,
    ) -> Result<Option<ConversationItem>, ConversationItemStorageError> {
        let si = &self.store.schema.conversation_items;
        let table = si.qualified_table(self.store.schema.owner.as_deref());
        let col_id = si.col("id");

        let mut select_cols = vec![si.col("id").to_string()];
        for field in &[
            "response_id",
            "item_type",
            "role",
            "content",
            "status",
            "created_at",
            "tenant",
        ] {
            if !si.is_skipped(field) {
                select_cols.push(si.col(field).to_string());
            }
        }

        let sql = format!(
            "SELECT {} FROM {table} WHERE {col_id} = $1",
            select_cols.join(", "),
        );

        let client = self.client().await?;
        let rows = query_cached(&client, &sql, &[&item_id.0.as_str()])
            .await
            .map_err(ConversationItemStorageError::from_pg)?;
        if rows.is_empty() {
            Ok(None)
        } else {
            Ok(Some(build_item_from_row(&rows[0], si)?))
        }
    }

    async fn is_item_linked(
        &self,
        conversation_id: &ConversationId,
        item_id: &ConversationItemId,
    ) -> ConversationItemResult<bool> {
        let (table, col_conv, col_item) = link_table(&self.store.schema);

        let sql = format!("SELECT COUNT(*) FROM {table} WHERE {col_conv} = $1 AND {col_item} = $2");

        let client = self.client().await?;
        let row = query_one_cached(
            &client,
            &sql,
            &[&conversation_id.0.as_str(), &item_id.0.as_str()],
        )
        .await
        .map_err(ConversationItemStorageError::from_pg)?;
        let count: i64 = row.get(0);
        Ok(count > 0)
    }

    async fn delete_item(
        &self,
        conversation_id: &ConversationId,
        item_id: &ConversationItemId,
    ) -> ConversationItemResult<()> {
        let (table, col_conv, col_item) = link_table(&self.store.schema);

        let sql = format!("DELETE FROM {table} WHERE {col_conv} = $1 AND {col_item} = $2");

        let client = self.client().await?;
        execute_cached(
            &client,
            &sql,
            &[&conversation_id.0.as_str(), &item_id.0.as_str()],
        )
        .await
        .map_err(ConversationItemStorageError::from_pg)?;
        Ok(())
    }
}

fn build_item_from_row(
    row: &Row,
    si: &TableConfig,
) -> Result<ConversationItem, ConversationItemStorageError> {
    let id: String = row.get(si.col("id"));
    let response_id: Option<String> = if si.is_skipped("response_id") {
        None
    } else {
        row.get(si.col("response_id"))
    };
    let item_type: String = if si.is_skipped("item_type") {
        String::new()
    } else {
        row.get(si.col("item_type"))
    };
    let role: Option<String> = if si.is_skipped("role") {
        None
    } else {
        row.get(si.col("role"))
    };
    let content: Value = if si.is_skipped("content") {
        Value::Null
    } else {
        let content_raw: Option<Value> = row.try_get(si.col("content")).map_err(|e| {
            ConversationItemStorageError::StorageError(format!(
                "failed to decode content column: {e}"
            ))
        })?;
        content_raw.unwrap_or(Value::Null)
    };
    let status: Option<String> = if si.is_skipped("status") {
        None
    } else {
        row.get(si.col("status"))
    };
    let created_at: DateTime<Utc> = if si.is_skipped("created_at") {
        Utc::now()
    } else {
        row.get(si.col("created_at"))
    };
    let tenant: Option<String> = if si.is_skipped("tenant") {
        None
    } else {
        row.get(si.col("tenant"))
    };

    Ok(ConversationItem {
        id: ConversationItemId(id),
        response_id,
        item_type,
        role,
        content,
        status,
        created_at,
        tenant,
    })
}

pub(super) struct PostgresResponseStorage {
    store: PostgresStore,
    select_base: String,
    store_path: StorePath,
}

impl PostgresResponseStorage {
    /// Choose the [`StorePath`] once, after schema bootstrap.
    pub async fn new(store: PostgresStore) -> Result<Self, ResponseStorageError> {
        let schema = &store.schema;
        let s = &schema.responses;
        let table = s.qualified_table(schema.owner.as_deref());
        let client = store
            .pool
            .get()
            .await
            .map_err(|e| ResponseStorageError::pool_unavailable(&e))?;
        let store_path = store_path_for(&client, &table, s.col("id")).await;
        let select_base = build_response_select_base(&store.schema);
        Ok(Self {
            store,
            select_base,
            store_path,
        })
    }

    async fn client(&self) -> Result<deadpool_postgres::Client, ResponseStorageError> {
        self.store
            .pool
            .get()
            .await
            .map_err(|e| ResponseStorageError::pool_unavailable(&e))
    }

    pub(crate) fn table_ddl(schema: &SchemaConfig) -> String {
        let s = &schema.responses;
        let table = s.qualified_table(schema.owner.as_deref());

        let mut col_defs = vec![format!("{} VARCHAR(64) PRIMARY KEY", s.col("id"))];
        let core_cols: [(&str, &str); 8] = [
            ("conversation_id", "VARCHAR(64)"),
            ("previous_response_id", "VARCHAR(64)"),
            ("input", "JSON"),
            ("created_at", "TIMESTAMPTZ"),
            ("safety_identifier", "VARCHAR(128)"),
            ("model", "VARCHAR(128)"),
            ("raw_response", "JSON"),
            ("tenant", "VARCHAR(255)"),
        ];
        for (logical, sql_type) in &core_cols {
            if !s.is_skipped(logical) {
                col_defs.push(format!("{} {sql_type}", s.col(logical)));
            }
        }
        col_defs.extend(extra_column_defs(s));

        format!(
            "CREATE TABLE IF NOT EXISTS {table} ({});",
            col_defs.join(", "),
        )
    }

    /// Skip the index if the schema omits the safety identifier added by migration v1.
    pub(crate) fn index_ddl(schema: &SchemaConfig) -> Option<String> {
        let s = &schema.responses;
        if s.is_skipped("safety_identifier") {
            return None;
        }
        let table = s.qualified_table(schema.owner.as_deref());
        Some(format!(
            "CREATE INDEX IF NOT EXISTS {SAFETY_INDEX} ON {table} ({});",
            s.col("safety_identifier")
        ))
    }

    pub(crate) fn safety_index_name(schema: &SchemaConfig) -> String {
        qualified_index(schema, SAFETY_INDEX)
    }

    /// Index only unstored records by status. Use [`nul_safe_json_text`] so the index
    /// accepts escaped NULs in model or client text.
    pub(crate) fn unstored_index_ddl(schema: &SchemaConfig) -> Option<String> {
        let s = &schema.responses;
        if s.is_skipped("raw_response") {
            return None;
        }
        let table = s.qualified_table(schema.owner.as_deref());
        let col_raw = s.col("raw_response");
        let status = nul_safe_json_text(col_raw, "status");
        let store = nul_safe_json_text(col_raw, "store");
        Some(format!(
            "CREATE INDEX IF NOT EXISTS {UNSTORED_INDEX} ON {table} (({status})) WHERE {store} = 'false';"
        ))
    }

    /// Match the `store` and `status` expressions in [`Self::unstored_index_ddl`] so the
    /// planner can use the index. Delete terminal unstored records ending before `$1` in epoch
    /// seconds. Use `completed_at` with `created_at` as a fallback when available. Skip the
    /// sweep without `raw_response`.
    pub(crate) fn unstored_sweep_sql(schema: &SchemaConfig) -> Option<String> {
        let s = &schema.responses;
        if s.is_skipped("raw_response") {
            return None;
        }
        let table = s.qualified_table(schema.owner.as_deref());
        let col_raw = s.col("raw_response");
        let store = nul_safe_json_text(col_raw, "store");
        let status = nul_safe_json_text(col_raw, "status");
        let completed_at = nul_safe_json_text(col_raw, "completed_at");
        let ended = if s.is_skipped("created_at") {
            format!("({completed_at})::bigint")
        } else {
            format!(
                "COALESCE(({completed_at})::bigint, EXTRACT(EPOCH FROM {})::bigint)",
                s.col("created_at")
            )
        };
        let terminal = sql_string_list(&TERMINAL_RESPONSE_STATUSES);
        Some(format!(
            "DELETE FROM {table} WHERE {store} = 'false' \
             AND {status} IN ({terminal}) \
             AND {ended} < $1"
        ))
    }

    pub(crate) fn legacy_unstored_index_name(schema: &SchemaConfig) -> String {
        qualified_index(schema, LEGACY_UNSTORED_INDEX)
    }

    pub(crate) fn legacy_unstored_index_drop_ddl(schema: &SchemaConfig) -> String {
        format!(
            "DROP INDEX CONCURRENTLY IF EXISTS {};",
            Self::legacy_unstored_index_name(schema)
        )
    }

    pub fn build_response_from_row(
        row: &Row,
        schema: &SchemaConfig,
    ) -> Result<StoredResponse, ResponseStorageError> {
        let s = &schema.responses;

        let id: String = row.get(s.col("id"));
        let conversation_id: Option<String> = if s.is_skipped("conversation_id") {
            None
        } else {
            row.get(s.col("conversation_id"))
        };
        let previous: Option<String> = if s.is_skipped("previous_response_id") {
            None
        } else {
            row.get(s.col("previous_response_id"))
        };
        let input_json: Option<Value> = if s.is_skipped("input") {
            None
        } else {
            row.try_get(s.col("input")).map_err(|e| {
                ResponseStorageError::StorageError(format!("failed to decode input column: {e}"))
            })?
        };
        let created_at: DateTime<Utc> = if s.is_skipped("created_at") {
            Utc::now()
        } else {
            row.get(s.col("created_at"))
        };
        let safety_identifier: Option<String> = if s.is_skipped("safety_identifier") {
            None
        } else {
            row.get(s.col("safety_identifier"))
        };
        let model: Option<String> = if s.is_skipped("model") {
            None
        } else {
            row.get(s.col("model"))
        };
        let raw_response_json: Option<Value> = if s.is_skipped("raw_response") {
            None
        } else {
            row.try_get(s.col("raw_response")).map_err(|e| {
                ResponseStorageError::StorageError(format!(
                    "failed to decode raw_response column: {e}"
                ))
            })?
        };

        let tenant: Option<String> = if s.is_skipped("tenant") {
            None
        } else {
            row.get(s.col("tenant"))
        };

        let previous_response_id = previous.map(ResponseId);
        let raw_response = raw_response_json.unwrap_or(Value::Null);
        let input = input_json.unwrap_or_else(|| Value::Array(Vec::new()));

        Ok(StoredResponse {
            id: ResponseId(id),
            previous_response_id,
            input,
            created_at,
            safety_identifier,
            model,
            conversation_id,
            raw_response,
            tenant,
        })
    }
}

/// Bind the caller at `$param` to match [`crate::tenant_scope_allows`]. Omitting the
/// tenant column removes the scope filter entirely.
fn tenant_scope_sql(s: &TableConfig, param: usize) -> Option<String> {
    if s.is_skipped("tenant") {
        return None;
    }
    let col = s.col("tenant");
    Some(format!(" AND ({col} IS NULL OR {col} = ${param})"))
}

/// Bind the output item ID at `$1`. Apply [`nul_safe_json_document`] before casting
/// each scanned document to `jsonb`. Without `raw_response` there is nothing to search.
fn find_by_output_item_sql(schema: &SchemaConfig, select_base: &str) -> Option<String> {
    let s = &schema.responses;
    if s.is_skipped("raw_response") {
        return None;
    }
    let document = nul_safe_json_document(s.col("raw_response"));
    let order = if s.is_skipped("created_at") {
        String::new()
    } else {
        format!(" ORDER BY {} DESC", s.col("created_at"))
    };
    Some(format!(
        "{select_base} WHERE {document}::jsonb @> jsonb_build_object('output', \
         jsonb_build_array(jsonb_build_object('id', $1::text))){order} LIMIT 1"
    ))
}

/// Both paths support replacing a queued response under its polling ID. The default table's
/// primary key permits an upsert. Configured tables without a usable unique ID index need
/// the locked merge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StorePath {
    /// The unique index arbitrates conflicts without an advisory lock. A cached
    /// statement takes one round trip.
    Upsert,
    /// Four round trips when cached (begin, lock, merge, commit). The transaction's
    /// advisory lock serializes merges for one ID across gateways sharing the database.
    LockedMerge,
}

/// For `ON CONFLICT (id)`, seek a valid immediate unique index on ID alone, without predicate or
/// expression. For table `$1`, try `$2` as given and in lowercase for unquoted column names.
const UNIQUE_ID_INDEX_SQL: &str = "SELECT EXISTS (\
    SELECT 1 FROM pg_catalog.pg_index i \
    JOIN pg_catalog.pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = i.indkey[0] \
    WHERE i.indrelid = to_regclass($1) AND i.indisunique AND i.indisvalid AND i.indimmediate \
    AND i.indnkeyatts = 1 AND i.indpred IS NULL AND i.indexprs IS NULL \
    AND (a.attname::text = $2 OR a.attname::text = lower($2)))";

/// Any failed catalog read (e.g. missing privileges or columns) selects the locked merge.
async fn store_path_for(
    client: &deadpool_postgres::Client,
    table: &str,
    id_col: &str,
) -> StorePath {
    let probe = client
        .query_one(UNIQUE_ID_INDEX_SQL, &[&table, &id_col])
        .await
        .map(|row| row.get::<_, bool>(0));
    match probe {
        Ok(true) => {
            tracing::info!(
                table,
                id_column = id_col,
                "Postgres response store: the id column has a unique index; a store is one INSERT ... ON CONFLICT statement"
            );
            StorePath::Upsert
        }
        Ok(false) => {
            tracing::warn!(
                table,
                id_column = id_col,
                "Postgres response store: no unique index on the id column; every store takes an advisory lock and an UPDATE-then-INSERT transaction (four round trips, and a table scan while no index covers the column). A unique index on {table} ({id_col}) makes a store one statement"
            );
            StorePath::LockedMerge
        }
        Err(e) => {
            tracing::warn!(
                table,
                id_column = id_col,
                error = %e,
                "Postgres response store: could not read the catalog for a unique index on the id column; stores take the locked UPDATE-then-INSERT path"
            );
            StorePath::LockedMerge
        }
    }
}

fn param_placeholders(n: usize) -> String {
    (1..=n)
        .map(|i| format!("${i}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Bind values in column order.
fn insert_sql(table: &str, col_names: &[&str]) -> String {
    format!(
        "INSERT INTO {table} ({}) VALUES ({})",
        col_names.join(", "),
        param_placeholders(col_names.len())
    )
}

/// Omitting a conflict target supports tables without a unique ID index. A zero count
/// means a uniqueness conflict, possibly on a different column.
fn insert_if_absent_sql(table: &str, col_names: &[&str]) -> String {
    format!("{} ON CONFLICT DO NOTHING", insert_sql(table, col_names))
}

fn link_table(schema: &SchemaConfig) -> (String, &str, &str) {
    let sl = &schema.conversation_item_links;
    (
        sl.qualified_table(schema.owner.as_deref()),
        sl.col("conversation_id"),
        sl.col("item_id"),
    )
}

/// The first two columns form the conversation and item key. To move an existing link
/// under [`ConversationItemStorage::link_item`], update its stamp. Extras update too.
fn link_sql(table: &str, col_names: &[&str]) -> String {
    let placeholders = param_placeholders(col_names.len());
    let columns = col_names.join(", ");
    let key = col_names
        .iter()
        .take(2)
        .copied()
        .collect::<Vec<_>>()
        .join(", ");
    let updates: Vec<String> = col_names
        .iter()
        .skip(2)
        .map(|col| format!("{col} = EXCLUDED.{col}"))
        .collect();
    if updates.is_empty() {
        return format!(
            "INSERT INTO {table} ({columns}) VALUES ({placeholders}) ON CONFLICT ({key}) DO NOTHING"
        );
    }
    format!(
        "INSERT INTO {table} ({columns}) VALUES ({placeholders}) ON CONFLICT ({key}) DO UPDATE SET {}",
        updates.join(", ")
    )
}

const LINKS_INDEX: &str = "conv_item_links_conv_idx";
const SAFETY_INDEX: &str = "responses_safety_idx";
const UNSTORED_INDEX: &str = "responses_unstored_text_idx";
const LEGACY_UNSTORED_INDEX: &str = "responses_unstored_idx";

/// Use the same owner-qualified name for `to_regclass` and `DROP INDEX`.
fn qualified_index(schema: &SchemaConfig, index: &str) -> String {
    match schema.owner.as_deref() {
        Some(owner) => format!("{owner}.{index}"),
        None => index.to_string(),
    }
}

/// `::jsonb` and JSON `->>` can fail on `\u0000` anywhere in a document. The index checks
/// each write and the lookup each scanned row. Substituting `\u0020` preserves length and
/// keeps literal backslash sequences valid. Dollar-quote both escapes so index, sweep and
/// lookup agree even with `standard_conforming_strings = off`, where plain literals can
/// reject the pattern at parse time and turn the replacement into a space.
fn nul_safe_json_document(col_raw: &str) -> String {
    format!("replace({col_raw}::text, $$\\u0000$$, $$\\u0020$$)")
}

fn nul_safe_json_text(col_raw: &str, field: &str) -> String {
    format!("{}::json->>'{field}'", nul_safe_json_document(col_raw))
}

/// When present, the tenant column requires an exact match, including NULL to NULL.
fn same_tenant_sql(col_names: &[&str], tenant: Option<&str>) -> Option<String> {
    let tenant = tenant?;
    let param = col_names.iter().position(|col| *col == tenant)? + 1;
    Some(format!("{tenant} IS NOT DISTINCT FROM ${param}"))
}

/// Put ID first. On conflict replace all other columns unless a tenant check fails.
/// With only an ID, leave the existing row unchanged.
fn upsert_sql(table: &str, col_names: &[&str], tenant: Option<&str>) -> String {
    let placeholders = param_placeholders(col_names.len());
    let id_col = col_names.first().copied().unwrap_or("id");
    let columns = col_names.join(", ");
    let updates: Vec<String> = col_names
        .iter()
        .skip(1)
        .map(|col| format!("{col} = EXCLUDED.{col}"))
        .collect();
    if updates.is_empty() {
        return format!(
            "INSERT INTO {table} ({columns}) VALUES ({placeholders}) ON CONFLICT ({id_col}) DO NOTHING"
        );
    }
    let guard = tenant
        .filter(|tenant| col_names.contains(tenant))
        .map(|tenant| format!(" WHERE {table}.{tenant} IS NOT DISTINCT FROM EXCLUDED.{tenant}"))
        .unwrap_or_default();
    format!(
        "INSERT INTO {table} ({columns}) VALUES ({placeholders}) ON CONFLICT ({id_col}) DO UPDATE SET {}{guard}",
        updates.join(", ")
    )
}

/// Hold the ID advisory lock first. Update matching rows subject to [`same_tenant_sql`]
/// and insert only if the ID is absent, even when the tenant guard blocks every update.
/// Return one row per write. Assigning ID to itself keeps SET nonempty and types every
/// parameter reused by the INSERT.
fn locked_merge_sql(table: &str, col_names: &[&str], tenant: Option<&str>) -> String {
    let placeholders = param_placeholders(col_names.len());
    let id_col = col_names.first().copied().unwrap_or("id");
    let assignments: Vec<String> = col_names
        .iter()
        .enumerate()
        .map(|(i, col)| format!("{col} = ${}", i + 1))
        .collect();
    let guard = same_tenant_sql(col_names, tenant)
        .map(|same| format!(" AND {same}"))
        .unwrap_or_default();
    format!(
        "WITH upd AS (UPDATE {table} SET {} WHERE {id_col} = $1{guard} RETURNING 1), \
         ins AS (INSERT INTO {table} ({}) SELECT {placeholders} \
         WHERE NOT EXISTS (SELECT 1 FROM {table} WHERE {id_col} = $1) RETURNING 1) \
         SELECT 1 FROM upd UNION ALL SELECT 1 FROM ins",
        assignments.join(", "),
        col_names.join(", ")
    )
}

/// Align parameters with columns, ID first, then unskipped fields and hook or default extras.
#[expect(
    clippy::ref_option,
    reason = "the previous id is pushed as a `&dyn ToSql` that lives as long as the caller's `Option<String>`"
)]
fn write_columns<'a>(
    s: &'a TableConfig,
    response: &'a StoredResponse,
    previous_id: &'a Option<String>,
    extra_cols: &'a [(&'a str, Option<String>)],
) -> (Vec<&'a str>, Vec<&'a (dyn ToSql + Sync)>) {
    let mut col_names: Vec<&str> = vec![s.col("id")];
    let mut params: Vec<&(dyn ToSql + Sync)> = vec![&response.id.0];
    if !s.is_skipped("conversation_id") {
        col_names.push(s.col("conversation_id"));
        params.push(&response.conversation_id);
    }
    if !s.is_skipped("previous_response_id") {
        col_names.push(s.col("previous_response_id"));
        params.push(previous_id);
    }
    if !s.is_skipped("input") {
        col_names.push(s.col("input"));
        params.push(&response.input);
    }
    if !s.is_skipped("created_at") {
        col_names.push(s.col("created_at"));
        params.push(&response.created_at);
    }
    if !s.is_skipped("safety_identifier") {
        col_names.push(s.col("safety_identifier"));
        params.push(&response.safety_identifier);
    }
    if !s.is_skipped("model") {
        col_names.push(s.col("model"));
        params.push(&response.model);
    }
    if !s.is_skipped("raw_response") {
        col_names.push(s.col("raw_response"));
        params.push(&response.raw_response);
    }
    if !s.is_skipped("tenant") {
        col_names.push(s.col("tenant"));
        params.push(&response.tenant);
    }
    for (name, val) in extra_cols {
        col_names.push(*name);
        params.push(val);
    }
    (col_names, params)
}

/// A missing status counts as open.
fn open_predicate(col_raw: &str) -> String {
    format!(
        "COALESCE({}, '') NOT IN ({})",
        nul_safe_json_text(col_raw, "status"),
        sql_string_list(&TERMINAL_RESPONSE_STATUSES)
    )
}

/// Skipping `raw_response` removes the status check but leaves any tenant guard intact.
fn open_predicate_for(s: &TableConfig) -> Option<String> {
    (!s.is_skipped("raw_response")).then(|| open_predicate(s.col("raw_response")))
}

/// Postgres evaluates the predicate on the current row under lock. With a status check,
/// a concurrent close that wins the lock prevents this update.
fn update_if_open_sql(table: &str, col_names: &[&str], open: Option<&str>) -> String {
    let id_col = col_names.first().copied().unwrap_or("id");
    let assignments: Vec<String> = col_names
        .iter()
        .enumerate()
        .map(|(i, col)| format!("{col} = ${}", i + 1))
        .collect();
    let condition = open.map(|open| format!(" AND {open}")).unwrap_or_default();
    format!(
        "UPDATE {table} SET {} WHERE {id_col} = $1{condition}",
        assignments.join(", ")
    )
}

/// A locally computed integer key allows the simple query protocol without preparation.
fn lock_sql(key: i64) -> String {
    format!("SELECT pg_advisory_xact_lock({key})")
}

/// All gateways must derive the same advisory lock key using FNV-1a over the ID bytes.
fn store_lock_key(id: &str) -> i64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let hash = id.bytes().fold(OFFSET_BASIS, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(PRIME)
    });
    hash as i64
}

#[async_trait]
impl ResponseStorage for PostgresResponseStorage {
    async fn store_response(
        &self,
        response: StoredResponse,
    ) -> Result<ResponseId, ResponseStorageError> {
        let s = &self.store.schema.responses;
        let table = s.qualified_table(self.store.schema.owner.as_deref());
        let previous_id = response.previous_response_id.as_ref().map(|r| r.0.clone());
        let hook_extra = current_extra_columns().unwrap_or_default();
        let extra_cols: Vec<(&str, Option<String>)> = resolve_extra_column_values(s, &hook_extra);
        let (col_names, params) = write_columns(s, &response, &previous_id, &extra_cols);
        let response_id = response.id.clone();
        let tenant = (!s.is_skipped("tenant")).then(|| s.col("tenant"));

        let mut client = self.client().await?;
        let store_err = ResponseStorageError::from_pg;
        let rows = match self.store_path {
            StorePath::Upsert => {
                execute_cached(&client, &upsert_sql(&table, &col_names, tenant), &params)
                    .await
                    .map_err(store_err)?
            }
            StorePath::LockedMerge => {
                // READ COMMITTED takes the merge snapshot after the lock wait, so a second
                // writer sees the first writer's committed insert.
                let tx = client
                    .build_transaction()
                    .isolation_level(IsolationLevel::ReadCommitted)
                    .start()
                    .await
                    .map_err(store_err)?;
                tx.batch_execute(&lock_sql(store_lock_key(&response_id.0)))
                    .await
                    .map_err(store_err)?;
                let sql = locked_merge_sql(&table, &col_names, tenant);
                let stmt = tx.prepare_cached(&sql).await.map_err(store_err)?;
                // A stale statement aborts the transaction. Evict it for the next store
                // on this connection without retrying here.
                let written = tx
                    .execute(&stmt, &params)
                    .await
                    .inspect_err(|error| {
                        if is_stale_statement(error) {
                            drop(tx.statement_cache.remove(&sql, &[]));
                        }
                    })
                    .map_err(store_err)?;
                tx.commit().await.map_err(store_err)?;
                written
            }
        };
        // A row under the id moved by neither part: another tenant holds it.
        if tenant.is_some() && rows == 0 {
            return Err(id_held_by_another_record());
        }
        tracing::debug!(
            path = ?self.store_path,
            rows,
            "Response stored in Postgres"
        );
        Ok(response_id)
    }

    async fn store_response_if_open(
        &self,
        response: StoredResponse,
    ) -> ResponseResult<ConditionalStore> {
        let s = &self.store.schema.responses;
        let table = s.qualified_table(self.store.schema.owner.as_deref());
        let previous_id = response.previous_response_id.as_ref().map(|r| r.0.clone());
        let hook_extra = current_extra_columns().unwrap_or_default();
        let extra_cols: Vec<(&str, Option<String>)> = resolve_extra_column_values(s, &hook_extra);
        let (col_names, params) = write_columns(s, &response, &previous_id, &extra_cols);
        let tenant = (!s.is_skipped("tenant")).then(|| s.col("tenant"));
        let same_tenant = same_tenant_sql(&col_names, tenant);
        let condition = [open_predicate_for(s), same_tenant.clone()]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join(" AND ");
        let sql = update_if_open_sql(
            &table,
            &col_names,
            (!condition.is_empty()).then_some(condition.as_str()),
        );

        let client = self.client().await?;
        let rows = execute_cached(&client, &sql, &params)
            .await
            .map_err(ResponseStorageError::from_pg)?;
        if rows > 0 {
            return Ok(ConditionalStore::Stored);
        }
        drop(client);
        let writer = same_tenant.map(|_| response.tenant.as_deref());
        unmoved_store_outcome(self.get_response(&response.id).await?, writer)
    }

    async fn update_response_object_if_open(
        &self,
        id: &ResponseId,
        raw_response: Value,
    ) -> ResponseResult<ConditionalStore> {
        let s = &self.store.schema.responses;
        if s.is_skipped("raw_response") {
            // No object column: nothing a transition could move.
            return Ok(ConditionalStore::Stored);
        }
        let table = s.qualified_table(self.store.schema.owner.as_deref());
        let col_raw = s.col("raw_response");
        let sql = update_if_open_sql(
            &table,
            &[s.col("id"), col_raw],
            Some(&open_predicate(col_raw)),
        );
        let client = self.client().await?;
        let rows = execute_cached(&client, &sql, &[&id.0, &raw_response])
            .await
            .map_err(ResponseStorageError::from_pg)?;
        if rows > 0 {
            return Ok(ConditionalStore::Stored);
        }
        drop(client);
        Ok(match self.get_response(id).await? {
            Some(current) => ConditionalStore::Closed(Box::new(current)),
            None => ConditionalStore::Missing,
        })
    }

    async fn get_response(
        &self,
        response_id: &ResponseId,
    ) -> Result<Option<StoredResponse>, ResponseStorageError> {
        let col_id = self.store.schema.responses.col("id");
        let sql = format!("{} WHERE {col_id} = $1", self.select_base);

        let client = self.client().await?;
        let rows = query_cached(&client, &sql, &[&response_id.0.as_str()])
            .await
            .map_err(ResponseStorageError::from_pg)?;
        if rows.is_empty() {
            return Ok(None);
        }
        Self::build_response_from_row(&rows[0], &self.store.schema).map(Some)
    }

    async fn find_response_by_output_item(
        &self,
        item_id: &str,
    ) -> ResponseResult<Option<StoredResponse>> {
        let Some(sql) = find_by_output_item_sql(&self.store.schema, &self.select_base) else {
            return Ok(None);
        };

        let client = self.client().await?;
        let rows = query_cached(&client, &sql, &[&item_id])
            .await
            .map_err(ResponseStorageError::from_pg)?;
        match rows.first() {
            Some(row) => Self::build_response_from_row(row, &self.store.schema).map(Some),
            None => Ok(None),
        }
    }

    async fn delete_response(&self, response_id: &ResponseId) -> ResponseResult<()> {
        let s = &self.store.schema.responses;
        let table = s.qualified_table(self.store.schema.owner.as_deref());
        let col_id = s.col("id");

        let client = self.client().await?;
        execute_cached(
            &client,
            &format!("DELETE FROM {table} WHERE {col_id} = $1"),
            &[&response_id.0.as_str()],
        )
        .await
        .map_err(ResponseStorageError::from_pg)?;
        Ok(())
    }

    async fn list_identifier_responses(
        &self,
        identifier: &str,
        tenant: Option<&str>,
        limit: Option<usize>,
    ) -> ResponseResult<Vec<StoredResponse>> {
        let s = &self.store.schema.responses;

        if s.is_skipped("safety_identifier") {
            return Ok(vec![]);
        }

        let col_safety = s.col("safety_identifier");
        let limit_i64: Option<i64> = limit.map(bound_count);

        let mut sql = format!("{} WHERE {col_safety} = $1", self.select_base);
        let mut params: Vec<&(dyn ToSql + Sync)> = vec![&identifier];
        if let Some(scope) = tenant_scope_sql(s, params.len() + 1) {
            sql.push_str(&scope);
            params.push(&tenant);
        }
        if !s.is_skipped("created_at") {
            sql.push_str(&format!(" ORDER BY {} DESC", s.col("created_at")));
        }
        if let Some(limit) = &limit_i64 {
            sql.push_str(&format!(" LIMIT ${}", params.len() + 1));
            params.push(limit);
        }

        let client = self.client().await?;
        let rows = query_cached(&client, &sql, &params)
            .await
            .map_err(ResponseStorageError::from_pg)?;

        let schema = &self.store.schema;
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            out.push(Self::build_response_from_row(&row, schema)?);
        }

        Ok(out)
    }

    async fn delete_unstored_older_than(&self, cutoff: DateTime<Utc>) -> ResponseResult<usize> {
        let Some(sql) = Self::unstored_sweep_sql(&self.store.schema) else {
            return Ok(0);
        };

        let client = self.client().await?;
        let cutoff_secs: i64 = cutoff.timestamp();
        let rows_deleted = client
            .execute(&sql, &[&cutoff_secs])
            .await
            .map_err(ResponseStorageError::from_pg)?;
        Ok(rows_deleted as usize)
    }

    async fn delete_identifier_responses(
        &self,
        identifier: &str,
        tenant: Option<&str>,
    ) -> ResponseResult<usize> {
        let s = &self.store.schema.responses;

        if s.is_skipped("safety_identifier") {
            return Ok(0);
        }

        let table = s.qualified_table(self.store.schema.owner.as_deref());
        let col_safety = s.col("safety_identifier");

        let mut sql = format!("DELETE FROM {table} WHERE {col_safety} = $1");
        let mut params: Vec<&(dyn ToSql + Sync)> = vec![&identifier];
        if let Some(scope) = tenant_scope_sql(s, params.len() + 1) {
            sql.push_str(&scope);
            params.push(&tenant);
        }

        let client = self.client().await?;
        let rows_deleted = execute_cached(&client, &sql, &params)
            .await
            .map_err(ResponseStorageError::from_pg)?;
        Ok(rows_deleted as usize)
    }
}

#[cfg(test)]
#[path = "../tests/unit/postgres/tests.rs"]
mod tests;
