//! `--secrets-auto-reload` watches `--client-cert-path`, `--client-key-path` and `--ca-cert-paths`.
//! After a TLS generation change, live workers refresh shared `reqwest::Client` handles lazily
//! while old pools drain.

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use parking_lot::Mutex;
use smg_service_discovery::fs_watch::notify;
use smg_worker::connection::http_client::WorkerHttpClientCache;
use tokio::task;
use tracing::{error, info, warn};

use crate::{config::RouterConfig, secrets::spawn_file_watch_loop};

/// For `reqwest::Identity::from_pem`, put the certificate chain before the private key and
/// end both with newlines.
pub(crate) fn combine_client_identity_pem(mut cert: Vec<u8>, key: &[u8]) -> Vec<u8> {
    if !cert.ends_with(b"\n") {
        cert.push(b'\n');
    }
    cert.extend_from_slice(key);
    if !cert.ends_with(b"\n") {
        cert.push(b'\n');
    }
    cert
}

/// Outbound worker TLS file paths configured at startup.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WorkerTlsFiles {
    pub client_cert: Option<PathBuf>,
    pub client_key: Option<PathBuf>,
    pub ca_certs: Vec<PathBuf>,
}

impl WorkerTlsFiles {
    pub fn from_router_config(config: &RouterConfig) -> Self {
        let sources = config.worker_tls_source_paths.as_deref();
        Self {
            client_cert: sources
                .and_then(|s| s.client_cert_path.as_ref())
                .map(PathBuf::from),
            client_key: sources
                .and_then(|s| s.client_key_path.as_ref())
                .map(PathBuf::from),
            ca_certs: sources
                .map(|s| s.ca_certs.iter().map(|c| PathBuf::from(&c.path)).collect())
                .unwrap_or_default(),
        }
    }

    pub fn any(&self) -> bool {
        self.count() > 0
    }

    pub fn count(&self) -> usize {
        usize::from(self.client_cert.is_some())
            + usize::from(self.client_key.is_some())
            + self.ca_certs.len()
    }

    /// Setting names for startup logging.
    pub fn names(&self) -> Vec<&'static str> {
        let mut names = Vec::new();
        if self.client_cert.is_some() {
            names.push("client-cert-path");
        }
        if self.client_key.is_some() {
            names.push("client-key-path");
        }
        if !self.ca_certs.is_empty() {
            names.push("ca-cert-paths");
        }
        names
    }

    fn paths(&self) -> impl Iterator<Item = &PathBuf> {
        self.client_cert
            .iter()
            .chain(self.client_key.iter())
            .chain(self.ca_certs.iter())
    }
}

/// Bound retries when a symlink such as Kubernetes `..data` moves between file reads.
const MAX_SNAPSHOT_ATTEMPTS: usize = 3;

/// Reloads worker TLS for the primary cache and optionally Grand Central's followed workers.
pub struct WorkerTlsReloader {
    files: WorkerTlsFiles,
    cache: Arc<WorkerHttpClientCache>,
    followed_cache: Option<Arc<WorkerHttpClientCache>>,
    initial_client_identity: Option<Vec<u8>>,
    programmatic_ca_certificates: Vec<Vec<u8>>,
    /// Hold across file reads and cache updates so concurrent reloads cannot interleave.
    turn: Mutex<()>,
}

impl WorkerTlsReloader {
    /// Returns `None` if no worker TLS paths are configured.
    pub fn new(files: WorkerTlsFiles, cache: Arc<WorkerHttpClientCache>) -> Option<Self> {
        if !files.any() {
            return None;
        }
        Some(Self {
            files,
            cache,
            followed_cache: None,
            initial_client_identity: None,
            programmatic_ca_certificates: Vec::new(),
            turn: Mutex::new(()),
        })
    }

    /// Call before initializing global observability or listeners so startup can be retried.
    /// Reject any `worker_tls_source_paths` CA whose `loaded_digest` has no remaining match in
    /// `config.ca_certificates`. Otherwise a file-backed root could become permanently trusted.
    pub fn validate_router_config(config: &RouterConfig) -> Result<(), String> {
        extract_programmatic_ca_certificates(config).map(|_| ())
    }

    /// Returns `None` without TLS paths. Otherwise fails on a digest mismatch as in
    /// [`Self::validate_router_config`]. Keeps in-memory TLS per [`Self::with_programmatic_tls`]
    /// and rotates optional followed roots per [`Self::with_followed_cache`].
    pub fn from_router_config(
        config: &RouterConfig,
        cache: Arc<WorkerHttpClientCache>,
        followed_cache: Option<Arc<WorkerHttpClientCache>>,
    ) -> Result<Option<Self>, String> {
        let files = WorkerTlsFiles::from_router_config(config);
        let Some(reloader) = Self::new(files, cache) else {
            return Ok(None);
        };
        let programmatic_cas = extract_programmatic_ca_certificates(config)?;
        Ok(Some(
            reloader
                .with_followed_cache(followed_cache)
                .with_programmatic_tls(config.client_identity.clone(), programmatic_cas),
        ))
    }

    /// Rotate Grand Central's followed CA roots with the primary cache. Reloads give the followed
    /// cache no client identity so followed workers never receive the gateway's client certificate.
    pub fn with_followed_cache(
        mut self,
        followed_cache: Option<Arc<WorkerHttpClientCache>>,
    ) -> Self {
        self.followed_cache = followed_cache;
        self
    }

    /// Use the in-memory identity only when both client paths are unset. Prepend programmatic CAs
    /// to freshly read roots on every reload so only retired file-backed roots drop out.
    pub fn with_programmatic_tls(
        mut self,
        client_identity: Option<Vec<u8>>,
        ca_certificates: Vec<Vec<u8>>,
    ) -> Self {
        self.initial_client_identity = client_identity;
        self.programmatic_ca_certificates = ca_certificates;
        self
    }

    /// The setting names of the worker TLS files this reloader watches.
    pub fn watched_names(&self) -> Vec<&'static str> {
        self.files.names()
    }

    #[deprecated(note = "use `WorkerTlsReloader::watched_names`")]
    pub fn files(&self) -> &WorkerTlsFiles {
        &self.files
    }

    /// Accept a snapshot only if canonical paths match before and after reading all files.
    /// If the snapshot fails, keep the previous TLS state. Never log file contents.
    ///
    /// [`WorkerHttpClientCache::reload_tls`] validates then swaps atomically per cache, primary
    /// first. Invalid PEM, empty CA bundles or a cert/key mismatch leave that cache unchanged.
    /// See [`Self::with_programmatic_tls`] and [`Self::with_followed_cache`] for TLS rules.
    /// On success, `true` means a cache advanced its TLS generation. `false` means the validated
    /// material was byte-for-byte unchanged in all configured caches.
    pub fn reload(&self) -> Result<bool, String> {
        let _turn = self.turn.lock();

        let snapshot = read_consistent_tls_snapshot(&self.files)?;
        let client_identity = match (snapshot.client_cert, snapshot.client_key) {
            (Some(cert), Some(key)) => Some(combine_client_identity_pem(cert, &key)),
            _ => self.initial_client_identity.clone(),
        };

        let mut ca_certificates =
            Vec::with_capacity(self.programmatic_ca_certificates.len() + snapshot.ca_certs.len());
        ca_certificates.extend(self.programmatic_ca_certificates.iter().cloned());
        ca_certificates.extend(snapshot.ca_certs);

        let primary_changed = self
            .cache
            .reload_tls(client_identity, ca_certificates.clone())?;
        let followed_changed = match &self.followed_cache {
            Some(followed) => followed.reload_tls(None, ca_certificates)?,
            None => false,
        };
        Ok(primary_changed || followed_changed)
    }

    /// Run one worker TLS reload off the async worker threads and log its outcome.
    pub async fn reload_logged(
        self: Arc<Self>,
        trigger: &'static str,
    ) -> Option<Result<bool, String>> {
        let span = tracing::Span::current();
        let reloaded = task::spawn_blocking(move || {
            span.in_scope(|| {
                let outcome = self.reload();
                match &outcome {
                    Ok(changed) => info!(
                        trigger,
                        changed,
                        generation = self.cache.tls_generation(),
                        files = self.files.count(),
                        "worker TLS files were reloaded"
                    ),
                    Err(error) => {
                        warn!(
                            trigger,
                            %error,
                            "worker TLS files were not reloaded; the previous TLS config stands"
                        );
                    }
                }
                outcome
            })
        })
        .await;
        match reloaded {
            Ok(outcome) => Some(outcome),
            Err(error) => {
                error!(trigger, %error, "worker TLS reload task did not complete");
                None
            }
        }
    }

    /// Reload on watched file changes, including staged renames and Kubernetes Secret or ConfigMap
    /// `..data` swaps. Watch configured and resolved target directories through the same loop as
    /// [`crate::secrets::SecretReloader::start_watching`].
    pub fn start_watching(self: Arc<Self>) -> notify::Result<task::JoinHandle<()>> {
        let paths: Vec<PathBuf> = self.files.paths().cloned().collect();
        spawn_file_watch_loop(paths, "worker TLS files", move || {
            let reloader = Arc::clone(&self);
            async move {
                let _ = reloader.reload_logged("watch").await;
            }
        })
    }
}

#[deprecated(note = "use `WorkerTlsReloader::reload_logged`")]
pub async fn reload_worker_tls_logged(
    reloader: Arc<WorkerTlsReloader>,
    trigger: &'static str,
) -> Option<Result<bool, String>> {
    reloader.reload_logged(trigger).await
}

#[deprecated(note = "use `WorkerTlsReloader::start_watching`")]
pub fn start_worker_tls_auto_reload(
    reloader: Arc<WorkerTlsReloader>,
) -> notify::Result<task::JoinHandle<()>> {
    reloader.start_watching()
}

/// Match each recorded source once by the load-time BLAKE3 digest of its PEM, without rereading.
/// This tolerates renames, aliases, reordering, files registered after build and startup rotations.
/// If replacing file-backed bytes after `build()`, keep `loaded_digest` in sync. A missing match
/// names the source path.
fn extract_programmatic_ca_certificates(config: &RouterConfig) -> Result<Vec<Vec<u8>>, String> {
    let Some(sources) = config.worker_tls_source_paths.as_deref() else {
        return Ok(config.ca_certificates.clone());
    };
    if sources.ca_certs.is_empty() {
        return Ok(config.ca_certificates.clone());
    }

    let mut remaining = config.ca_certificates.clone();
    for source in &sources.ca_certs {
        let Some(pos) = remaining
            .iter()
            .position(|entry| *blake3::hash(entry).as_bytes() == source.loaded_digest)
        else {
            return Err(format!(
                "worker TLS CA source '{}' has a recorded loaded_digest that matches no entry in RouterConfig::ca_certificates",
                source.path
            ));
        };
        remaining.remove(pos);
    }
    Ok(remaining)
}

#[derive(Debug, PartialEq, Eq)]
struct TlsSnapshot {
    client_cert: Option<Vec<u8>>,
    client_key: Option<Vec<u8>>,
    ca_certs: Vec<Vec<u8>>,
}

#[derive(Debug, PartialEq, Eq)]
struct ResolvedTlsPaths {
    client_cert: Option<PathBuf>,
    client_key: Option<PathBuf>,
    ca_certs: Vec<PathBuf>,
}

fn resolve_tls_paths(files: &WorkerTlsFiles) -> Result<ResolvedTlsPaths, String> {
    let client_cert = files
        .client_cert
        .as_deref()
        .map(|p| canonicalize_tls_file(p, "client certificate"))
        .transpose()?;
    let client_key = files
        .client_key
        .as_deref()
        .map(|p| canonicalize_tls_file(p, "client key"))
        .transpose()?;
    let mut ca_certs = Vec::with_capacity(files.ca_certs.len());
    for path in &files.ca_certs {
        ca_certs.push(canonicalize_tls_file(path, "CA certificate")?);
    }
    Ok(ResolvedTlsPaths {
        client_cert,
        client_key,
        ca_certs,
    })
}

fn read_consistent_tls_snapshot(files: &WorkerTlsFiles) -> Result<TlsSnapshot, String> {
    read_tls_snapshot_with(files, |_| {})
}

/// Require both client paths or neither. Allow up to `MAX_SNAPSHOT_ATTEMPTS` total attempts
/// for resolution failures or changed canonical paths.
fn read_tls_snapshot_with(
    files: &WorkerTlsFiles,
    mut after_reads_hook: impl FnMut(usize),
) -> Result<TlsSnapshot, String> {
    if files.client_cert.is_some() != files.client_key.is_some() {
        return Err(
            "Both --client-cert-path and --client-key-path must be configured together".to_string(),
        );
    }

    for attempt in 0..MAX_SNAPSHOT_ATTEMPTS {
        let before = match resolve_tls_paths(files) {
            Ok(resolved) => resolved,
            Err(err) => {
                if attempt + 1 < MAX_SNAPSHOT_ATTEMPTS {
                    continue;
                }
                return Err(err);
            }
        };

        let read_result = (|| -> Result<TlsSnapshot, String> {
            let client_cert = before
                .client_cert
                .as_deref()
                .map(|p| read_tls_file(p, "client certificate"))
                .transpose()?;
            let client_key = before
                .client_key
                .as_deref()
                .map(|p| read_tls_file(p, "client key"))
                .transpose()?;
            let mut ca_certs = Vec::with_capacity(before.ca_certs.len());
            for path in &before.ca_certs {
                ca_certs.push(read_tls_file(path, "CA certificate")?);
            }
            Ok(TlsSnapshot {
                client_cert,
                client_key,
                ca_certs,
            })
        })();

        let snapshot = match read_result {
            Ok(snapshot) => snapshot,
            Err(err) => {
                // Kubelet may remove an old revision after a `..data` swap. Retry a read error
                // only if re-resolution shows a path change and another attempt remains.
                if attempt + 1 < MAX_SNAPSHOT_ATTEMPTS
                    && resolve_tls_paths(files).is_ok_and(|now| now != before)
                {
                    continue;
                }
                return Err(err);
            }
        };

        after_reads_hook(attempt);

        let after = match resolve_tls_paths(files) {
            Ok(resolved) => resolved,
            Err(err) => {
                if attempt + 1 < MAX_SNAPSHOT_ATTEMPTS {
                    continue;
                }
                return Err(err);
            }
        };

        if before == after {
            return Ok(snapshot);
        }
    }

    Err(
        "Worker TLS files changed concurrently during reload; keeping previous TLS configuration"
            .to_string(),
    )
}

fn canonicalize_tls_file(path: &Path, description: &str) -> Result<PathBuf, String> {
    std::fs::canonicalize(path).map_err(|e| {
        format!(
            "Failed to resolve {description} path '{}': {e}",
            path.display()
        )
    })
}

fn read_tls_file(path: &Path, description: &str) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| {
        format!(
            "Failed to read {description} from '{}': {e}",
            path.display()
        )
    })
}

#[cfg(test)]
#[path = "../tests/unit/worker_tls_reload/tests.rs"]
mod tests;
