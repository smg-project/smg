use std::{
    collections::{hash_map::DefaultHasher, HashMap},
    hash::{Hash, Hasher},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use lru::LruCache;
use parking_lot::Mutex;
use rmcp::{service::RunningService, RoleClient};

use super::config::{McpProxyConfig, McpServerConfig, McpTransport};
use crate::{error::McpResult, inventory::ToolEntry};

type McpClient = RunningService<RoleClient, ()>;
type EvictionCallback = Arc<dyn Fn(&PoolKey) + Send + Sync>;

/// Store token, header, and stdio environment credentials as a hash only.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PoolKey {
    pub url: String,
    pub auth_hash: u64,
    pub tenant_id: Option<String>,
}

impl PoolKey {
    pub fn new(url: impl Into<String>, auth_hash: u64, tenant_id: Option<String>) -> Self {
        Self {
            url: url.into(),
            auth_hash,
            tenant_id,
        }
    }

    pub fn from_config(config: &McpServerConfig, tenant_id: Option<String>) -> Self {
        let (url, auth_hash) = match &config.transport {
            McpTransport::Streamable {
                url,
                token,
                headers,
            }
            | McpTransport::Sse {
                url,
                token,
                headers,
            } => (url.clone(), Self::hash_auth(token.as_ref(), headers)),
            McpTransport::Stdio {
                command,
                args,
                envs,
            } => (
                format!("stdio:{}:{}", command, args.join(" ")),
                Self::hash_stdio(command, args, envs),
            ),
        };
        Self {
            url,
            auth_hash,
            tenant_id,
        }
    }

    fn hash_stdio(command: &str, args: &[String], envs: &HashMap<String, String>) -> u64 {
        let mut hasher = DefaultHasher::new();
        Self::hash_framed(&mut hasher, "stdio");
        Self::hash_framed(&mut hasher, command);
        args.len().hash(&mut hasher);
        for arg in args {
            Self::hash_framed(&mut hasher, arg);
        }
        envs.len().hash(&mut hasher);
        let mut sorted_envs: Vec<_> = envs.iter().collect();
        sorted_envs.sort_by_key(|(k, _)| *k);
        for (key, value) in sorted_envs {
            Self::hash_framed(&mut hasher, key);
            Self::hash_framed(&mut hasher, value);
        }
        hasher.finish()
    }

    fn hash_framed(hasher: &mut DefaultHasher, value: &str) {
        value.len().hash(hasher);
        hasher.write(value.as_bytes());
    }

    /// Hash token and headers. Returns 0 if no auth info.
    fn hash_auth(token: Option<&String>, headers: &HashMap<String, String>) -> u64 {
        if token.is_none() && headers.is_empty() {
            return 0;
        }

        let mut hasher = DefaultHasher::new();

        if let Some(t) = token {
            t.hash(&mut hasher);
        }

        if !headers.is_empty() {
            let mut sorted_headers: Vec<_> = headers.iter().collect();
            sorted_headers.sort_by_key(|(k, _)| *k);
            for (key, value) in sorted_headers {
                key.hash(&mut hasher);
                value.hash(&mut hasher);
            }
        }

        hasher.finish()
    }

    #[inline]
    pub fn url(&self) -> &str {
        &self.url
    }
}

/// The opener pools the connection before listing tools, so a `Pending` hit lists for itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Listing {
    Pending,
    Listed,
    Failed(String),
}

#[derive(Clone)]
pub(crate) struct CachedConnection {
    pub client: Arc<McpClient>,
    pub listing: Listing,
    /// Empty until listed with this connection's credentials and tenant.
    pub tools: Arc<[ToolEntry]>,
}

impl CachedConnection {
    pub fn new(client: Arc<McpClient>) -> Self {
        Self {
            client,
            listing: Listing::Pending,
            tools: Arc::from([]),
        }
    }
}

/// Several keys for one URL yield `Ambiguous`. Callers must fail closed to avoid
/// executing with another caller's credentials or tenant.
pub(crate) enum UrlLookup {
    Found(Arc<McpClient>),
    NotFound,
    Ambiguous,
}

#[derive(Debug, PartialEq, Eq)]
enum UrlMatch {
    None,
    Unique,
    Ambiguous,
}

fn classify_url_match<'a>(keys: impl Iterator<Item = &'a PoolKey>, url: &str) -> UrlMatch {
    let mut count = 0usize;
    for key in keys {
        if key.url == url {
            count += 1;
            if count > 1 {
                return UrlMatch::Ambiguous;
            }
        }
    }
    if count == 0 {
        UrlMatch::None
    } else {
        UrlMatch::Unique
    }
}

/// Thread-safe LRU connection pool for dynamic MCP servers.
pub struct McpConnectionPool {
    connections: Arc<Mutex<LruCache<PoolKey, CachedConnection>>>,
    connection_count: AtomicUsize,
    max_connections: usize,
    global_proxy: Option<McpProxyConfig>,
    eviction_callback: Option<EvictionCallback>,
}

impl McpConnectionPool {
    const DEFAULT_MAX_CONNECTIONS: usize = 200;

    /// Create pool with defaults (200 connections, proxy from env).
    pub fn new() -> Self {
        Self::with_full_config(Self::DEFAULT_MAX_CONNECTIONS, McpProxyConfig::from_env())
    }

    pub fn with_capacity(max_connections: usize) -> Self {
        Self::with_full_config(max_connections, McpProxyConfig::from_env())
    }

    pub fn with_full_config(max_connections: usize, global_proxy: Option<McpProxyConfig>) -> Self {
        let max_connections = max_connections.max(1);
        let cache_cap =
            std::num::NonZeroUsize::new(max_connections).unwrap_or(std::num::NonZeroUsize::MIN);
        Self {
            connections: Arc::new(Mutex::new(LruCache::new(cache_cap))),
            connection_count: AtomicUsize::new(0),
            max_connections,
            global_proxy,
            eviction_callback: None,
        }
    }

    /// The callback runs under the pool lock, on eviction and on `remove`, and gets the key
    /// only when no earlier pooled connection to that URL remains.
    pub fn set_eviction_callback<F>(&mut self, callback: F)
    where
        F: Fn(&PoolKey) + Send + Sync + 'static,
    {
        self.eviction_callback = Some(Arc::new(callback));
    }

    pub async fn get_or_create<F, Fut>(
        &self,
        key: PoolKey,
        server_config: McpServerConfig,
        connect_fn: F,
    ) -> McpResult<Arc<McpClient>>
    where
        F: FnOnce(McpServerConfig, Option<McpProxyConfig>) -> Fut,
        Fut: std::future::Future<Output = McpResult<McpClient>>,
    {
        {
            let mut connections = self.connections.lock();
            if let Some(cached) = connections.get(&key) {
                return Ok(Arc::clone(&cached.client));
            }
        }

        let client = connect_fn(server_config.clone(), self.global_proxy.clone()).await?;
        let client_arc = Arc::new(client);

        let cached = CachedConnection::new(Arc::clone(&client_arc));
        {
            let mut connections = self.connections.lock();
            // Keep any connection pooled for this key while we awaited `connect_fn`; drop ours.
            if let Some(pooled) = connections.get(&key) {
                return Ok(Arc::clone(&pooled.client));
            }
            match connections.push(key, cached) {
                Some((evicted_key, _)) => {
                    // Replacement leaves the count unchanged. See `set_eviction_callback`.
                    if let Some(callback) = &self.eviction_callback {
                        let url_still_held = connections.iter().any(|(pooled, held)| {
                            !Arc::ptr_eq(&held.client, &client_arc) && pooled.url == evicted_key.url
                        });
                        if !url_still_held {
                            callback(&evicted_key);
                        }
                    }
                }
                None => {
                    self.connection_count.fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        Ok(client_arc)
    }

    pub fn len(&self) -> usize {
        self.connection_count.load(Ordering::Relaxed)
    }

    pub fn is_empty(&self) -> bool {
        self.connection_count.load(Ordering::Relaxed) == 0
    }

    pub fn clear(&self) {
        let mut connections = self.connections.lock();
        connections.clear();
        self.connection_count.store(0, Ordering::Relaxed);
    }

    pub fn stats(&self) -> PoolStats {
        PoolStats {
            total_connections: self.connection_count.load(Ordering::Relaxed),
            capacity: self.max_connections,
        }
    }

    /// Records `listing` only if `key` still holds this exact `client`, and returns whether `store`
    /// ran. `store` runs under the pool lock so an evicted client cannot add tools nothing clears.
    pub(crate) fn set_listing(
        &self,
        key: &PoolKey,
        client: &Arc<McpClient>,
        listing: Listing,
        tools: Arc<[ToolEntry]>,
        store: impl FnOnce(),
    ) -> bool {
        let mut connections = self.connections.lock();
        let Some(cached) = connections
            .peek_mut(key)
            .filter(|cached| Arc::ptr_eq(&cached.client, client))
        else {
            return false;
        };
        store();
        // On failure keep this connection's earlier tools, as the inventory does.
        if listing == Listing::Listed {
            cached.tools = tools;
        }
        cached.listing = listing;
        true
    }

    pub(crate) fn listed_tools(&self, key: &PoolKey) -> Option<Arc<[ToolEntry]>> {
        self.connections
            .lock()
            .peek(key)
            .map(|cached| Arc::clone(&cached.tools))
    }

    /// Remove and decrement the count only if `key` still holds this `client`.
    pub(crate) fn remove(&self, key: &PoolKey, client: &Arc<McpClient>) {
        let mut connections = self.connections.lock();
        if connections
            .peek(key)
            .is_none_or(|cached| !Arc::ptr_eq(&cached.client, client))
        {
            return;
        }
        connections.pop(key);
        self.connection_count.fetch_sub(1, Ordering::Relaxed);
        if let Some(callback) = &self.eviction_callback {
            if !connections.iter().any(|(pooled, _)| pooled.url == key.url) {
                callback(key);
            }
        }
    }

    pub(crate) fn is_listed(&self, key: &PoolKey) -> bool {
        matches!(
            self.connections.lock().peek(key),
            Some(cached) if cached.listing == Listing::Listed
        )
    }

    pub fn list_keys(&self) -> Vec<PoolKey> {
        self.connections
            .lock()
            .iter()
            .map(|(key, _)| key.clone())
            .collect()
    }

    /// Get connection, promoting in LRU.
    pub fn get(&self, key: &PoolKey) -> Option<Arc<McpClient>> {
        self.connections
            .lock()
            .get(key)
            .map(|cached| Arc::clone(&cached.client))
    }

    pub fn contains(&self, key: &PoolKey) -> bool {
        self.connections.lock().contains(key)
    }

    /// O(n) under the lock; returns a connection only for a unique match (see [`UrlLookup`]).
    pub(crate) fn get_unique_by_url(&self, url: &str) -> UrlLookup {
        let connections = self.connections.lock();
        match classify_url_match(connections.iter().map(|(key, _)| key), url) {
            UrlMatch::None => UrlLookup::NotFound,
            UrlMatch::Ambiguous => UrlLookup::Ambiguous,
            UrlMatch::Unique => match connections.iter().find(|(key, _)| key.url == url) {
                Some((_, cached)) => UrlLookup::Found(Arc::clone(&cached.client)),
                None => UrlLookup::NotFound,
            },
        }
    }

    /// Look up a connection by URL when exactly one pooled identity matches.
    #[deprecated(
        note = "use get() with a full PoolKey; URL-only lookup fails closed when ambiguous"
    )]
    pub fn get_by_url(&self, url: &str) -> Option<Arc<McpClient>> {
        match self.get_unique_by_url(url) {
            UrlLookup::Found(client) => Some(client),
            UrlLookup::NotFound | UrlLookup::Ambiguous => None,
        }
    }
}

impl Default for McpConnectionPool {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone)]
pub struct PoolStats {
    pub total_connections: usize,
    pub capacity: usize,
}

#[cfg(test)]
#[path = "../../tests/unit/core/pool/tests.rs"]
mod tests;
