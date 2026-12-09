//! Hot reload of outbound worker TLS credentials (`--client-cert-path`,
//! `--client-key-path`, and `--ca-cert-paths`) under `--secrets-auto-reload`.
//!
//! When any watched file changes (including Kubernetes Secret/ConfigMap
//! `..data` symlink swaps, symlink target updates in another directory, and
//! staged-file renames), the configured files are re-read from disk, combined
//! and validated by [`WorkerHttpClientCache::reload_tls`], and swapped
//! atomically with a generation bump so live workers lazily refresh their
//! shared `reqwest::Client` handles while old pools drain. Any read error,
//! invalid PEM, empty CA bundle, or cert/key mismatch leaves the previously
//! active worker TLS configuration untouched.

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

/// Combine a PEM-encoded client certificate chain and private key into a
/// single PEM buffer for `reqwest::Identity::from_pem` (certificate first,
/// then private key, with trailing newlines guaranteed).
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
    /// Path to the mTLS client certificate (`--client-cert-path`).
    pub client_cert: Option<PathBuf>,
    /// Path to the mTLS client private key (`--client-key-path`).
    pub client_key: Option<PathBuf>,
    /// Paths to CA certificate bundles (`--ca-cert-paths`).
    pub ca_certs: Vec<PathBuf>,
}

impl WorkerTlsFiles {
    /// Extract the configured worker TLS paths from a [`RouterConfig`].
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

    /// Whether any worker TLS file path is configured.
    pub fn any(&self) -> bool {
        self.count() > 0
    }

    /// Total number of configured worker TLS file paths.
    pub fn count(&self) -> usize {
        usize::from(self.client_cert.is_some())
            + usize::from(self.client_key.is_some())
            + self.ca_certs.len()
    }

    /// Setting names represented by the configured paths, for startup posture
    /// logging.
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

/// Maximum attempts to read all configured TLS files from a consistent symlink
/// snapshot (for example, guarding against a Kubernetes `..data` swap landing
/// between individual file reads).
const MAX_SNAPSHOT_ATTEMPTS: usize = 3;

/// Reloads outbound worker TLS files into a live [`WorkerHttpClientCache`]
/// (and optionally a Grand Central followed-worker cache).
pub struct WorkerTlsReloader {
    files: WorkerTlsFiles,
    cache: Arc<WorkerHttpClientCache>,
    /// Optional Grand Central followed-worker HTTP client cache, reloaded with
    /// updated CA roots and `None` client identity so followed workers never
    /// receive the gateway's client certificate.
    followed_cache: Option<Arc<WorkerHttpClientCache>>,
    /// Initial in-memory client identity retained across reloads when
    /// `client_cert`/`client_key` paths are unset (mixed programmatic + file
    /// configurations).
    initial_client_identity: Option<Vec<u8>>,
    /// Programmatic (non-file-backed) CA certificates retained across reloads
    /// alongside any file-backed `ca_certs`.
    programmatic_ca_certificates: Vec<Vec<u8>>,
    /// Serializes reloads so concurrent callers never interleave file reads
    /// and cache updates.
    turn: Mutex<()>,
}

impl WorkerTlsReloader {
    /// Create a reloader for `files` targeting `cache`, or `None` when no
    /// worker TLS file paths are configured.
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

    /// Validate that every file-backed [`crate::config::WorkerTlsCaSource`]
    /// recorded in `config.worker_tls_source_paths` still matches an entry in
    /// `config.ca_certificates` by `loaded_digest`.
    ///
    /// Called early during server startup (before global observability
    /// singletons or listeners are initialized) so a mismatched CA digest fails
    /// cleanly and can be corrected before retrying startup.
    pub fn validate_router_config(config: &RouterConfig) -> Result<(), String> {
        extract_programmatic_ca_certificates(config).map(|_| ())
    }

    /// Build a reloader from `config`, preserving any non-file-backed
    /// in-memory `client_identity` or `ca_certificates` alongside the
    /// configured file paths, and optionally reloading `followed_cache`'s CA
    /// roots on change.
    ///
    /// Returns `Err` if any recorded [`crate::config::WorkerTlsCaSource`]
    /// has a `loaded_digest` that matches no entry in `config.ca_certificates`,
    /// refusing to silently treat an updated file-backed CA as a permanent
    /// programmatic trust root.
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

    /// Attach a Grand Central followed-worker client cache whose CA roots
    /// should rotate alongside the primary cache (always with `None` client
    /// identity).
    pub fn with_followed_cache(
        mut self,
        followed_cache: Option<Arc<WorkerHttpClientCache>>,
    ) -> Self {
        self.followed_cache = followed_cache;
        self
    }

    /// Record programmatic (non-file-backed) in-memory TLS material retained
    /// across reloads alongside file-backed paths.
    ///
    /// - `client_identity` is used whenever `client_cert`/`client_key` paths
    ///   are unset.
    /// - `ca_certificates` are always kept and prepended before freshly read
    ///   file-backed `ca_certs`, so programmatic roots survive CA file
    ///   rotations while retired file-backed roots are dropped.
    pub fn with_programmatic_tls(
        mut self,
        client_identity: Option<Vec<u8>>,
        ca_certificates: Vec<Vec<u8>>,
    ) -> Self {
        self.initial_client_identity = client_identity;
        self.programmatic_ca_certificates = ca_certificates;
        self
    }

    /// The configured worker TLS file paths.
    pub fn files(&self) -> &WorkerTlsFiles {
        &self.files
    }

    /// Re-read all configured worker TLS files from a consistent symlink
    /// snapshot, validate them, and atomically publish the updated TLS state
    /// to the worker HTTP client cache (and to the Grand Central
    /// followed-worker cache with `None` client identity, when configured).
    ///
    /// Preserves non-file-backed programmatic `client_identity` (when cert/key
    /// paths are unset) and programmatic `ca_certificates` (prepended before
    /// freshly read file-backed CAs). Fails closed on any I/O error,
    /// concurrent symlink swap during reads, invalid PEM, empty CA bundle, or
    /// mismatched client cert/key pair: the previous TLS config stays in force.
    /// Never logs file contents.
    ///
    /// Returns `Ok(true)` if the validated material changed and the cache's
    /// generation advanced, or `Ok(false)` if the files are byte-for-byte
    /// unchanged.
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
}

/// Separate programmatic (in-memory) CA certificates from file-backed entries
/// recorded in `config.worker_tls_source_paths`, so file rotations keep
/// programmatic roots while retiring old file-backed roots.
///
/// Each [`crate::config::WorkerTlsCaSource`] carries the load-time BLAKE3
/// digest of the PEM bytes loaded from it, so renames, symlink aliases,
/// `ca_certificates` reordering, post-build registered files, and
/// startup-time rotations each account for their own entry one-to-one
/// without filesystem re-reads or cross-file interference. Returns an error
/// naming `source.path` if any recorded digest matches no remaining entry in
/// `config.ca_certificates` (for example if a caller refreshed
/// `ca_certificates` after `build()` without updating `loaded_digest`).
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

/// Read all configured TLS files from one consistent canonicalized symlink
/// snapshot, retrying up to [`MAX_SNAPSHOT_ATTEMPTS`] times if a symlink (such
/// as Kubernetes `..data`) moves concurrently while files are being read.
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
                // Retry if the symlink target moved (e.g. kubelet cleaned up
                // the previous timestamped directory right after a `..data`
                // swap); otherwise fail immediately.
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

/// Run one worker TLS reload off the async worker threads and log its outcome.
pub async fn reload_worker_tls_logged(
    reloader: Arc<WorkerTlsReloader>,
    trigger: &'static str,
) -> Option<Result<bool, String>> {
    let span = tracing::Span::current();
    let reloaded = task::spawn_blocking(move || {
        span.in_scope(|| {
            let outcome = reloader.reload();
            match &outcome {
                Ok(changed) => info!(
                    trigger,
                    changed,
                    generation = reloader.cache.tls_generation(),
                    files = reloader.files.count(),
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

/// Watch the directories containing the configured worker TLS files (and any
/// resolved symlink target directories) and reload the worker HTTP client
/// cache whenever any watched file or Kubernetes `..data` symlink changes.
///
/// Shares the directory-watching loop with [`crate::secrets::start_auto_reload`].
pub fn start_worker_tls_auto_reload(
    reloader: Arc<WorkerTlsReloader>,
) -> notify::Result<task::JoinHandle<()>> {
    let paths: Vec<PathBuf> = reloader.files.paths().cloned().collect();
    spawn_file_watch_loop(paths, "worker TLS files", move || {
        let reloader = Arc::clone(&reloader);
        async move {
            let _ = reload_worker_tls_logged(reloader, "watch").await;
        }
    })
}

#[cfg(test)]
#[path = "../tests/unit/worker_tls_reload/tests.rs"]
mod tests;
