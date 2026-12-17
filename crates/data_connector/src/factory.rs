use std::{sync::Arc, time::Duration};

use tokio::sync::oneshot;
use tracing::info;
use url::Url;

use crate::{
    bounded::{
        BoundedConversationItemStorage, BoundedConversationStorage, BoundedResponseStorage,
        CallBound,
    },
    config::{HistoryBackend, MemoryConfig, OracleConfig, PostgresConfig, RedisConfig},
    core::{ConversationItemStorage, ConversationStorage, ResponseStorage},
    hooked::{HookedConversationItemStorage, HookedConversationStorage, HookedResponseStorage},
    hooks::StorageHook,
    memory::{MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage},
    noop::{NoOpConversationItemStorage, NoOpConversationStorage, NoOpResponseStorage},
    oracle::{OracleConversationItemStorage, OracleConversationStorage, OracleResponseStorage},
    postgres::{
        PostgresConversationItemStorage, PostgresConversationStorage, PostgresResponseStorage,
        PostgresStore,
    },
    redis::{
        RedisConversationItemStorage, RedisConversationStorage, RedisResponseStorage, RedisStore,
    },
};

pub struct StorageBundle {
    pub response_storage: Arc<dyn ResponseStorage>,
    pub conversation_storage: Arc<dyn ConversationStorage>,
    pub conversation_item_storage: Arc<dyn ConversationItemStorage>,
}

pub struct StorageFactoryConfig<'a> {
    pub backend: &'a HistoryBackend,
    pub oracle: Option<&'a OracleConfig>,
    pub postgres: Option<&'a PostgresConfig>,
    pub redis: Option<&'a RedisConfig>,
    /// Bounds of the memory backend; `None` = [`MemoryConfig::default`].
    pub memory: Option<&'a MemoryConfig>,
    /// Wraps all three handles. Hook time falls outside remote store timeouts.
    pub hook: Option<Arc<dyn StorageHook>>,
}

/// An unreachable history store prevents startup. Postgres and Redis allow `op_timeout_secs`
/// for a connection and round trip. Oracle uses the pool wait for its synchronous login.
/// A refusal fails immediately. A missed deadline reports the bound.
#[derive(Debug)]
pub(crate) enum StoreContactError {
    Failed(String),
    NoAnswer,
}

/// Run synchronous login or bootstrap on a dedicated thread. Runtime shutdown waits for
/// `spawn_blocking` tasks, so a stalled driver could otherwise prevent exit after timeout.
/// `None` waits indefinitely. A timeout returns `NoAnswer` while the thread can continue
/// until the driver returns or the process exits. `Failed` carries the cause. Keep thread
/// errors generic because either startup step can fail.
pub(crate) async fn contact_blocking<T: Send + 'static>(
    bound: Option<Duration>,
    connect: impl FnOnce() -> Result<T, String> + Send + 'static,
) -> Result<T, StoreContactError> {
    let (tx, rx) = oneshot::channel();
    std::thread::Builder::new()
        .name("history-store-start-up".to_string())
        .spawn(move || {
            // The receiver is gone when the bound fired first: nothing to do.
            let _ = tx.send(connect());
        })
        .map_err(|e| {
            StoreContactError::Failed(format!("the start-up thread could not start: {e}"))
        })?;
    let answer = match bound {
        Some(bound) => match tokio::time::timeout(bound, rx).await {
            Ok(answer) => answer,
            Err(_elapsed) => return Err(StoreContactError::NoAnswer),
        },
        None => rx.await,
    };
    match answer {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(cause)) => Err(StoreContactError::Failed(cause)),
        Err(_gone) => Err(StoreContactError::Failed(
            "the start-up thread ended without an answer".to_string(),
        )),
    }
}

/// Callers must mask passwords in store URLs before formatting the error.
fn contact_error(backend: &str, store: &str, bound: Duration, err: StoreContactError) -> String {
    match err {
        StoreContactError::Failed(cause) => {
            format!("the {backend} history backend at {store} is unreachable at start-up: {cause}")
        }
        StoreContactError::NoAnswer => format!(
            "the {backend} history backend at {store} did not answer within the start-up bound of {} s",
            bound.as_secs()
        ),
    }
}

/// Mask the password in URL userinfo and `password` query parameters for logs, errors
/// and configuration views. Postgres accepts either form.
pub fn redacted_url(url: &str) -> String {
    match Url::parse(url) {
        Ok(mut parsed) => {
            if parsed.password().is_some() {
                let _ = parsed.set_password(Some("****"));
            }
            if parsed
                .query_pairs()
                .any(|(key, _)| key.eq_ignore_ascii_case("password"))
            {
                let pairs: Vec<(String, String)> = parsed
                    .query_pairs()
                    .map(|(key, value)| {
                        let value = if key.eq_ignore_ascii_case("password") {
                            "****".to_string()
                        } else {
                            value.into_owned()
                        };
                        (key.into_owned(), value)
                    })
                    .collect();
                parsed.query_pairs_mut().clear().extend_pairs(pairs);
            }
            parsed.to_string()
        }
        Err(_) => "<redacted>".to_string(),
    }
}

/// Create all configured storage handles.
///
/// # Errors
/// Returns error string if required configuration is missing or initialization fails
pub async fn create_storage(config: StorageFactoryConfig<'_>) -> Result<StorageBundle, String> {
    let bundle = match config.backend {
        HistoryBackend::Memory => {
            let memory = config.memory.copied().unwrap_or_default();
            memory.validate()?;
            info!(
                "Initializing data connector: Memory (at most {} responses and {} items, retention {})",
                memory.max_responses,
                memory.max_items,
                memory
                    .retention()
                    .map_or_else(|| "none".to_string(), |r| format!("{} s", r.as_secs()))
            );
            StorageBundle {
                response_storage: Arc::new(MemoryResponseStorage::with_config(&memory)),
                conversation_storage: Arc::new(MemoryConversationStorage::with_config(&memory)),
                conversation_item_storage: Arc::new(MemoryConversationItemStorage::with_config(
                    &memory,
                )),
            }
        }
        HistoryBackend::None => {
            info!("Initializing data connector: None (no persistence)");
            StorageBundle {
                response_storage: Arc::new(NoOpResponseStorage::new()),
                conversation_storage: Arc::new(NoOpConversationStorage::new()),
                conversation_item_storage: Arc::new(NoOpConversationItemStorage::new()),
            }
        }
        HistoryBackend::Oracle => {
            let oracle_cfg = config
                .oracle
                .ok_or("oracle configuration is required when history_backend=oracle")?;
            oracle_cfg
                .validate_bounds()
                .map_err(|e| format!("Invalid Oracle configuration: {e}"))?;

            info!(
                "Initializing data connector: Oracle ATP (pool: {}-{}, op_timeout_secs: {})",
                oracle_cfg.pool_min, oracle_cfg.pool_max, oracle_cfg.op_timeout_secs
            );

            // A timeout ends the wait. The thread runs until the driver returns.
            let storages = bounded(
                create_oracle_storage(oracle_cfg).await?,
                CallBound::new("oracle", oracle_cfg.op_timeout()),
            );

            info!("Data connector initialized successfully: Oracle ATP");
            storages
        }
        HistoryBackend::Postgres => {
            let postgres_cfg = config
                .postgres
                .ok_or("Postgres configuration is required when history_backend=postgres")?;
            // Reject a zero `op_timeout_secs` by name before it can fail every call.
            postgres_cfg
                .validate_bounds()
                .map_err(|e| format!("Invalid Postgres configuration: {e}"))?;

            let log_db_url = redacted_url(&postgres_cfg.db_url);

            info!(
                "Initializing data connector: Postgres (db_url: {}, pool_max: {}, op_timeout_secs: {})",
                log_db_url, postgres_cfg.pool_max, postgres_cfg.op_timeout_secs
            );

            let storages = bounded(
                create_postgres_storage(postgres_cfg).await?,
                CallBound::new("postgres", postgres_cfg.op_timeout()),
            );

            info!("Data connector initialized successfully: Postgres");
            storages
        }
        HistoryBackend::Redis => {
            let redis_cfg = config
                .redis
                .ok_or("Redis configuration is required when history_backend=redis")?;
            redis_cfg
                .validate_bounds()
                .map_err(|e| format!("Invalid Redis configuration: {e}"))?;

            let log_redis_url = redacted_url(&redis_cfg.url);

            info!(
                "Initializing data connector: Redis (url: {}, pool_max: {}, op_timeout_secs: {})",
                log_redis_url, redis_cfg.pool_max, redis_cfg.op_timeout_secs
            );

            let storages = bounded(
                create_redis_storage(redis_cfg).await?,
                CallBound::new("redis", redis_cfg.op_timeout()),
            );

            info!("Data connector initialized successfully: Redis");
            storages
        }
    };

    if let Some(hook) = config.hook {
        info!("Wrapping storage backends with hook");
        Ok(StorageBundle {
            response_storage: Arc::new(HookedResponseStorage::new(
                bundle.response_storage,
                hook.clone(),
            )),
            conversation_storage: Arc::new(HookedConversationStorage::new(
                bundle.conversation_storage,
                hook.clone(),
            )),
            conversation_item_storage: Arc::new(HookedConversationItemStorage::new(
                bundle.conversation_item_storage,
                hook,
            )),
        })
    } else {
        Ok(bundle)
    }
}

fn bounded(bundle: StorageBundle, bound: CallBound) -> StorageBundle {
    StorageBundle {
        response_storage: Arc::new(BoundedResponseStorage::new(bundle.response_storage, bound)),
        conversation_storage: Arc::new(BoundedConversationStorage::new(
            bundle.conversation_storage,
            bound,
        )),
        conversation_item_storage: Arc::new(BoundedConversationItemStorage::new(
            bundle.conversation_item_storage,
            bound,
        )),
    }
}

async fn create_oracle_storage(oracle_cfg: &OracleConfig) -> Result<StorageBundle, String> {
    use crate::oracle::OracleStore;

    let store = OracleStore::new(oracle_cfg)?;
    // With no pool wait bound, `NoAnswer` cannot occur and the fallback duration is unused.
    let bound = oracle_cfg.pool_timeout();
    let conn = store.contact(bound).await.map_err(|err| {
        contact_error(
            "Oracle",
            &oracle_cfg.connect_descriptor,
            bound.unwrap_or_default(),
            err,
        )
    })?;
    // Run migrations off the runtime workers without a deadline. If the store stops
    // answering after login, startup can stall here.
    let bootstrap_store = store.clone();
    contact_blocking(None, move || {
        bootstrap_store.bootstrap(
            &conn,
            &[
                OracleConversationStorage::init_schema,
                OracleConversationItemStorage::init_schema,
                OracleResponseStorage::init_schema,
            ],
        )?;
        drop(conn);
        Ok(())
    })
    .await
    .map_err(|err| match err {
        StoreContactError::Failed(cause) => cause,
        StoreContactError::NoAnswer => "the start-up bootstrap gave no answer".to_string(),
    })?;

    Ok(StorageBundle {
        response_storage: Arc::new(OracleResponseStorage::new(store.clone())),
        conversation_storage: Arc::new(OracleConversationStorage::new(store.clone())),
        conversation_item_storage: Arc::new(OracleConversationItemStorage::new(store)),
    })
}

async fn create_postgres_storage(postgres_cfg: &PostgresConfig) -> Result<StorageBundle, String> {
    let store = PostgresStore::new(postgres_cfg.clone())?;
    let bound = postgres_cfg.op_timeout();
    store.contact(bound).await.map_err(|err| {
        contact_error("Postgres", &redacted_url(&postgres_cfg.db_url), bound, err)
    })?;
    store
        .bootstrap()
        .await
        .map_err(|err| format!("failed to initialize the Postgres schema: {err}"))?;
    let postgres_resp = PostgresResponseStorage::new(store.clone())
        .await
        .map_err(|err| format!("failed to initialize Postgres response storage: {err}"))?;
    let postgres_conv = PostgresConversationStorage::new(store.clone());
    let postgres_item = PostgresConversationItemStorage::new(store);

    Ok(StorageBundle {
        response_storage: Arc::new(postgres_resp),
        conversation_storage: Arc::new(postgres_conv),
        conversation_item_storage: Arc::new(postgres_item),
    })
}

async fn create_redis_storage(redis_cfg: &RedisConfig) -> Result<StorageBundle, String> {
    let store = RedisStore::new(redis_cfg.clone())?;
    let bound = redis_cfg.op_timeout();
    store
        .contact(bound)
        .await
        .map_err(|err| contact_error("Redis", &redacted_url(&redis_cfg.url), bound, err))?;
    let redis_resp = RedisResponseStorage::new(store.clone());
    let redis_conv = RedisConversationStorage::new(store.clone());
    let redis_item = RedisConversationItemStorage::new(store);

    Ok(StorageBundle {
        response_storage: Arc::new(redis_resp),
        conversation_storage: Arc::new(redis_conv),
        conversation_item_storage: Arc::new(redis_item),
    })
}

#[cfg(test)]
#[path = "../tests/unit/factory/tests.rs"]
mod tests;
