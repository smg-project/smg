use tokio_postgres::GenericClient;

use crate::{core::describe_error, schema::SchemaConfig};

/// A single forward-only schema migration.
pub struct Migration {
    pub version: u32,
    pub description: &'static str,
    pub up: fn(&SchemaConfig) -> Vec<String>,
}

pub const VERSIONS_TABLE: &str = "_schema_versions";

/// Held per transaction; earlier builds hold the same key at session level while they migrate, and
/// the two kinds exclude each other.
pub(crate) const POSTGRES_SCHEMA_LOCK_ID: i64 = 0x736D_675F_6D69_6772;

fn oracle_versions_table(schema: &SchemaConfig) -> String {
    match &schema.owner {
        Some(owner) => format!("{owner}.\"{VERSIONS_TABLE}\""),
        None => format!("\"{VERSIONS_TABLE}\""),
    }
}

pub fn oracle_create_versions_table(schema: &SchemaConfig) -> String {
    let table = oracle_versions_table(schema);
    format!(
        "CREATE TABLE {table} (\
         version NUMBER(10) NOT NULL PRIMARY KEY, \
         description VARCHAR2(512), \
         applied_at TIMESTAMP DEFAULT SYSTIMESTAMP NOT NULL)"
    )
}

pub fn postgres_create_versions_table() -> String {
    format!(
        "CREATE TABLE IF NOT EXISTS {VERSIONS_TABLE} (\
         version INTEGER NOT NULL PRIMARY KEY, \
         description VARCHAR(512), \
         applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW())"
    )
}

fn pending_migrations_error(
    backend: &str,
    current: u32,
    pending: &[&Migration],
    schema: &SchemaConfig,
) -> String {
    let mut msg = format!(
        "Schema migration required (current version: {current}, \
         latest version: {}).\n\n\
         The following migrations need to be applied:\n",
        pending.last().map_or(current, |m| m.version)
    );

    let versions_insert = if backend == "oracle" {
        format!(
            "INSERT INTO {} (version, description) VALUES",
            oracle_versions_table(schema),
        )
    } else {
        format!("INSERT INTO {VERSIONS_TABLE} (version, description) VALUES")
    };

    for m in pending {
        msg.push_str(&format!("\n  v{}: {}\n", m.version, m.description));
        let stmts = (m.up)(schema);
        for stmt in &stmts {
            if !stmt.is_empty() {
                msg.push_str(&format!("    {stmt}\n"));
            }
        }
        msg.push_str(&format!(
            "    {versions_insert} ({}, '{}');\n",
            m.version, m.description,
        ));
    }

    msg.push_str(&format!(
        "\nTo apply automatically, set `auto_migrate: true` in your {backend} schema config \
         (the YAML file given by `--schema-config`, or the `{backend}.schema` block of the \
         gateway's config), or set the environment variable `DB_AUTO_MIGRATE=true`.\n\
         To skip, set `version: {}` in that schema config to mark your schema as already up to date.",
        pending.last().map_or(current, |m| m.version)
    ));

    msg
}

fn pending_migrations<'a>(
    backend: &str,
    current: u32,
    migrations: &'a [Migration],
    config_version: Option<u32>,
    auto_migrate: bool,
    schema: &SchemaConfig,
) -> Result<Option<Vec<&'a Migration>>, String> {
    let effective_start = current.max(config_version.unwrap_or(0));

    let pending: Vec<&Migration> = migrations
        .iter()
        .filter(|m| m.version > effective_start)
        .collect();

    if pending.is_empty() {
        tracing::debug!(current_version = effective_start, "schema is up to date");
        return Ok(None);
    }

    if !auto_migrate {
        return Err(pending_migrations_error(
            backend,
            effective_start,
            &pending,
            schema,
        ));
    }

    tracing::info!(
        current_version = effective_start,
        pending = pending.len(),
        "applying schema migrations"
    );

    Ok(Some(pending))
}

pub(crate) fn schema_ahead_check(
    backend: &str,
    current: u32,
    migrations: &[Migration],
    config_version: Option<u32>,
) -> Result<(), String> {
    if schema_ahead_override(backend, current, migrations, config_version)? {
        tracing::warn!(
            backend,
            schema_version = current,
            latest_known = migrations.last().map_or(0, |m| m.version),
            "the schema is ahead of the migrations this build knows; running on the schema config's `version`"
        );
    }
    Ok(())
}

/// `Ok(false)` when the schema is not ahead, `Ok(true)` when it is and the config `version` allows
/// it, the refusal otherwise.
pub(crate) fn schema_ahead_override(
    backend: &str,
    current: u32,
    migrations: &[Migration],
    config_version: Option<u32>,
) -> Result<bool, String> {
    let latest = migrations.last().map_or(0, |m| m.version);
    if current <= latest {
        return Ok(false);
    }
    if config_version.is_some_and(|version| version >= current) {
        return Ok(true);
    }
    Err(format!(
        "The {backend} schema is at version {current}, ahead of the latest migration this build knows \
         (v{latest}). This build does not know the shape of a newer schema: upgrade the gateway to the \
         build that migrated the database, or set `version: {current}` in the {backend} schema config to \
         run this build against it anyway."
    ))
}

pub(crate) trait OracleSchemaSteps {
    fn recorded_version(&self) -> Result<Option<u32>, String>;
    fn create_tables(&self) -> Result<(), String>;
    fn migrate(
        &self,
        migrations: &[Migration],
        config_version: Option<u32>,
    ) -> Result<Vec<u32>, String>;
}

/// The recorded version is checked before any table is created: Oracle DDL commits as it runs, so
/// this order is what keeps a refused newer database untouched.
pub(crate) fn bootstrap_oracle_schema(
    steps: &impl OracleSchemaSteps,
    migrations: &[Migration],
    config_version: Option<u32>,
) -> Result<(), String> {
    if let Some(current) = steps.recorded_version()? {
        schema_ahead_check("oracle", current, migrations, config_version)?;
    }
    steps.create_tables()?;
    let applied = steps.migrate(migrations, config_version)?;
    if !applied.is_empty() {
        // Once more: indexes on the columns the migrations added.
        steps.create_tables()?;
    }
    Ok(())
}

/// Runs the pending Oracle migrations on a synchronous `oracle::Connection` and returns the
/// versions it applied.
pub fn run_oracle_migrations(
    conn: &oracle::Connection,
    schema: &SchemaConfig,
    migrations: &[Migration],
    config_version: Option<u32>,
    auto_migrate: bool,
) -> Result<Vec<u32>, String> {
    ensure_oracle_versions_table(conn, schema)?;

    let current = oracle_current_version(conn, schema)?;
    // A newer build may have migrated the database since the early check (rolling update, and
    // Oracle has no schema lock); the override's warning was already logged, so this only refuses.
    schema_ahead_override("oracle", current, migrations, config_version)?;
    let Some(pending) = pending_migrations(
        "oracle",
        current,
        migrations,
        config_version,
        auto_migrate,
        schema,
    )?
    else {
        return Ok(Vec::new());
    };

    let versions_table = oracle_versions_table(schema);

    let mut applied = Vec::new();
    for migration in pending {
        // Oracle DDL implicitly commits, so a failed version INSERT leaves the change unrecorded
        // and it is re-run on the next startup: all Oracle migrations MUST be idempotent.
        let stmts = (migration.up)(schema);
        for stmt in &stmts {
            if stmt.is_empty() {
                continue;
            }
            conn.execute(stmt, &[]).map_err(|e| {
                format!(
                    "migration v{} ({}) failed: {}",
                    migration.version, migration.description, e
                )
            })?;
        }
        // ORA-00001 (unique constraint) means another instance already applied this migration
        // concurrently: safe to skip, since the DDL statements above are idempotent.
        match conn.execute(
            &format!("INSERT INTO {versions_table} (version, description) VALUES (:1, :2)"),
            &[&migration.version, &migration.description],
        ) {
            Ok(_) => {
                conn.commit().map_err(|e| format!("commit failed: {e}"))?;
            }
            Err(e) if e.db_error().is_some_and(|de| de.code() == 1) => {
                tracing::info!(
                    version = migration.version,
                    "migration already applied by another instance, skipping"
                );
                continue;
            }
            Err(e) => {
                return Err(format!(
                    "failed to record migration v{}: {}",
                    migration.version, e
                ));
            }
        }

        tracing::info!(
            version = migration.version,
            description = migration.description,
            "applied migration"
        );
        applied.push(migration.version);
    }

    let final_version = oracle_current_version(conn, schema)?;
    tracing::info!(
        schema_version = final_version,
        "schema version after migrations"
    );

    Ok(applied)
}

/// The table is always created with a quoted identifier, since `_` cannot start an unquoted Oracle
/// identifier, so the catalog keeps the lowercase name.
pub(crate) fn oracle_versions_table_exists_sql(schema: &SchemaConfig) -> String {
    match &schema.owner {
        Some(owner) => format!(
            "SELECT COUNT(*) FROM all_tables WHERE owner = '{}' AND table_name = '{VERSIONS_TABLE}'",
            owner.to_ascii_uppercase()
        ),
        None => {
            format!("SELECT COUNT(*) FROM user_tables WHERE table_name = '{VERSIONS_TABLE}'")
        }
    }
}

fn oracle_versions_table_exists(
    conn: &oracle::Connection,
    schema: &SchemaConfig,
) -> Result<bool, String> {
    let present: i64 = conn
        .query_row_as(&oracle_versions_table_exists_sql(schema), &[])
        .map_err(|e| format!("failed to check for {VERSIONS_TABLE} table: {e}"))?;
    Ok(present > 0)
}

pub(crate) fn oracle_recorded_version(
    conn: &oracle::Connection,
    schema: &SchemaConfig,
) -> Result<Option<u32>, String> {
    if !oracle_versions_table_exists(conn, schema)? {
        return Ok(None);
    }
    oracle_current_version(conn, schema).map(Some)
}

fn ensure_oracle_versions_table(
    conn: &oracle::Connection,
    schema: &SchemaConfig,
) -> Result<(), String> {
    if !oracle_versions_table_exists(conn, schema)? {
        let ddl = oracle_create_versions_table(schema);
        if let Err(err) = conn.execute(&ddl, &[]) {
            // ORA-00955: another instance created the table between our check and this CREATE.
            if err.db_error().is_some_and(|de| de.code() == 955) {
                tracing::debug!("versions table created by concurrent instance, proceeding");
            } else {
                return Err(format!("failed to create {VERSIONS_TABLE} table: {err}"));
            }
        }
        conn.commit().map_err(|e| format!("commit failed: {e}"))?;
    }
    Ok(())
}

fn oracle_current_version(conn: &oracle::Connection, schema: &SchemaConfig) -> Result<u32, String> {
    let versions_table = oracle_versions_table(schema);
    let row: Option<i64> = conn
        .query_row_as_named(&format!("SELECT MAX(version) FROM {versions_table}"), &[])
        .map_err(|e| format!("failed to read current schema version: {e}"))?;

    Ok(row.unwrap_or(0) as u32)
}

/// `tx` must hold [`POSTGRES_SCHEMA_LOCK_ID`] and have created the versions table.
pub async fn run_postgres_migrations(
    tx: &tokio_postgres::Transaction<'_>,
    schema: &SchemaConfig,
    migrations: &[Migration],
    config_version: Option<u32>,
    auto_migrate: bool,
) -> Result<Vec<u32>, String> {
    let current = postgres_current_version(tx).await?;
    let Some(pending) = pending_migrations(
        "postgres",
        current,
        migrations,
        config_version,
        auto_migrate,
        schema,
    )?
    else {
        return Ok(Vec::new());
    };

    let mut applied = Vec::new();
    for migration in pending {
        let stmts = (migration.up)(schema);
        for stmt in &stmts {
            if stmt.is_empty() {
                continue;
            }
            tx.batch_execute(stmt).await.map_err(|e| {
                format!(
                    "migration v{} ({}) failed: {}",
                    migration.version,
                    migration.description,
                    describe_error(&e)
                )
            })?;
        }

        tx.execute(
            &format!("INSERT INTO {VERSIONS_TABLE} (version, description) VALUES ($1, $2)"),
            &[&(migration.version as i32), &migration.description],
        )
        .await
        .map_err(|e| {
            format!(
                "failed to record migration v{}: {}",
                migration.version,
                describe_error(&e)
            )
        })?;

        tracing::info!(
            version = migration.version,
            description = migration.description,
            "applied migration"
        );
        applied.push(migration.version);
    }

    let final_version = postgres_current_version(tx).await?;
    tracing::info!(
        schema_version = final_version,
        "schema version after migrations"
    );

    Ok(applied)
}

/// The statement that records one migration as applied, doing nothing when its version is already
/// recorded.
pub fn postgres_stamp_version_sql() -> String {
    format!(
        "INSERT INTO {VERSIONS_TABLE} (version, description) VALUES ($1, $2) \
         ON CONFLICT (version) DO NOTHING"
    )
}

/// Records every migration in `migrations` as applied inside `tx`, for a fresh database whose
/// tables were just created in their final shape.
pub async fn stamp_postgres_versions(
    tx: &tokio_postgres::Transaction<'_>,
    migrations: &[Migration],
) -> Result<(), String> {
    let sql = postgres_stamp_version_sql();
    for migration in migrations {
        tx.execute(&sql, &[&(migration.version as i32), &migration.description])
            .await
            .map_err(|e| {
                format!(
                    "failed to record migration v{} on the fresh database: {}",
                    migration.version,
                    describe_error(&e)
                )
            })?;
    }
    Ok(())
}

/// The query that tells whether the table named by `$1`, schema-qualified or not, exists on the
/// connection's search path.
pub fn postgres_table_exists_sql() -> &'static str {
    "SELECT to_regclass($1) IS NOT NULL"
}

/// Whether `table` exists in the database `tx` is connected to.
pub async fn postgres_table_exists(
    tx: &tokio_postgres::Transaction<'_>,
    table: &str,
) -> Result<bool, String> {
    let row = tx
        .query_one(postgres_table_exists_sql(), &[&table])
        .await
        .map_err(|e| {
            format!(
                "failed to check for the {table} table: {}",
                describe_error(&e)
            )
        })?;
    Ok(row.get(0))
}

pub(crate) async fn postgres_current_version(client: &impl GenericClient) -> Result<u32, String> {
    let row = client
        .query_one(
            &format!("SELECT COALESCE(MAX(version), 0) FROM {VERSIONS_TABLE}"),
            &[],
        )
        .await
        .map_err(|e| {
            format!(
                "failed to read current schema version: {}",
                describe_error(&e)
            )
        })?;

    let version: i32 = row.get(0);
    Ok(version as u32)
}

#[cfg(test)]
#[path = "../tests/unit/versioning/tests.rs"]
mod tests;
