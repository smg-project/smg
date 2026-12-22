//! File worker discovery from a JSON manifest; a failed read leaves the last good snapshot in
//! place, so a half-written or broken file never removes a worker.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

use openai_protocol::worker::{WorkerInfo, WorkerSpec, WorkerType};
use serde::{Deserialize, Serialize};
use smg_worker::identity::{
    endpoint::{Endpoint, EndpointKey},
    url_door::{listed_worker_url_refusal_under, DoorSettings},
};
use tokio::{sync::mpsc, task, time};
use tracing::{info, warn};

use super::{
    config::{DiscoveryConfigError, DiscoveryConfigResult},
    host::DiscoveryHost,
    provider::{DiscoveredWorker, DiscoveryKind, Roles},
    reconciler::DesiredState,
    series,
    snapshot::{LastGood, SnapshotError},
};
use crate::fs_watch::{settle, DirectoryWatch};

const MANIFEST_VERSION: u64 = 1;

/// File discovery's settings: the manifest path, the check interval and the routing roles.
#[derive(Debug, Clone)]
pub struct FileProviderConfig {
    /// The manifest. An absent file is a retryable error, not an empty fleet.
    pub path: PathBuf,
    pub check_interval: Duration,
    roles: Roles,
}

impl FileProviderConfig {
    /// Fails when `roles` is `None`; the roles decide which worker types a manifest may list.
    pub fn new(
        path: PathBuf,
        check_interval: Duration,
        roles: Option<Roles>,
    ) -> DiscoveryConfigResult<Self> {
        let roles = roles.ok_or_else(|| DiscoveryConfigError::ValidationFailed {
            reason: "File discovery needs regular, prefill-decode or encode-prefill-decode routing"
                .to_string(),
        })?;
        Ok(Self {
            path,
            check_interval,
            roles,
        })
    }
}

/// The version alone, read before the full parse so an unsupported version is
/// reported as one rather than as whatever unknown field it introduced.
#[derive(Deserialize)]
struct ManifestVersion {
    version: u64,
}

/// The manifest as the file holds it, and as a host writes its registry out (see
/// [`export_manifest`]).
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    /// Checked by [`ManifestVersion`]; named here so it is a known field.
    #[serde(rename = "version")]
    _version: u64,
    workers: Vec<ManifestWorker>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    warnings: Vec<String>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestWorker {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    worker_type: Option<WorkerType>,
    #[serde(skip_serializing_if = "Option::is_none")]
    bootstrap_port: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    kv_connector: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    kv_role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    kv_engine_id: Option<String>,
}

/// No `id` is written: an id that changed with every restart of the exporter would re-register the
/// fleet on every reader.
pub fn export_manifest(workers: &[WorkerInfo]) -> Manifest {
    let mut lowest_rank: HashMap<&str, usize> = HashMap::new();
    for info in workers {
        if let (Some(base), Some(rank)) = (info.spec.dp_base_url.as_deref(), info.spec.dp_rank) {
            let lowest = lowest_rank.entry(base).or_insert(rank);
            *lowest = (*lowest).min(rank);
        }
    }

    let mut warnings = Vec::new();
    let mut records = Vec::with_capacity(workers.len());
    for info in workers {
        let spec = &info.spec;
        if let (Some(base), Some(rank)) = (spec.dp_base_url.as_deref(), spec.dp_rank) {
            if lowest_rank.get(base) != Some(&rank) {
                continue;
            }
        }
        let address = spec.dp_base_url.as_deref().unwrap_or(&spec.url);
        // An address that fails to parse is not written raw, as it may carry a credential.
        let Ok(endpoint) = Endpoint::parse(address) else {
            warnings.push(format!(
                "{}: not exported, the address does not parse",
                Endpoint::redacted_str(address)
            ));
            continue;
        };
        let url = endpoint.without_credentials().render();
        if endpoint.has_credentials() {
            warnings.push(format!("{url}: url credentials not exported"));
        }
        if spec.api_key.is_some() {
            warnings.push(format!("{url}: api_key not exported"));
        }
        records.push(ManifestWorker {
            id: None,
            url,
            worker_type: Some(spec.worker_type),
            bootstrap_port: info
                .operator_bootstrap_port
                .or(spec.bootstrap_port)
                .filter(|_| takes_bootstrap_port(spec.worker_type)),
            model_id: info.model_id.clone(),
            kv_connector: spec.kv_connector.clone(),
            kv_role: spec.kv_role.clone(),
            kv_engine_id: spec.kv_engine_id.clone(),
        });
    }
    Manifest {
        _version: MANIFEST_VERSION,
        workers: records,
        warnings,
    }
}

impl ManifestWorker {
    fn into_worker(self, roles: Roles, door: DoorSettings) -> Result<DiscoveredWorker, String> {
        let written = self.url.trim();
        if let Some(reason) = listed_worker_url_refusal_under(written, door) {
            return Err(format!("invalid url: {reason}"));
        }
        let endpoint = Endpoint::parse(&self.url).map_err(|e| format!("invalid url: {e}"))?;
        // Checked again on the address as kept: rendering drops a path's trailing slashes, which
        // the check ignores under `http` and `https` alone.
        let kept = endpoint.render();
        let kept_refusal = (kept != written)
            .then(|| listed_worker_url_refusal_under(&kept, door))
            .flatten();
        if let Some(reason) = kept_refusal {
            return Err(format!("invalid url: {reason}"));
        }

        let worker_type = match self.worker_type {
            Some(worker_type) if roles.allows(worker_type) => worker_type,
            Some(worker_type) => {
                return Err(format!(
                    "worker_type '{worker_type}' is not used in {} routing",
                    roles.name()
                ))
            }
            None => roles
                .default_type()
                .ok_or_else(|| format!("worker_type is required in {} routing", roles.name()))?,
        };

        if self.bootstrap_port == Some(0) {
            return Err("bootstrap_port must be between 1 and 65535".to_string());
        }
        if self.bootstrap_port.is_some() && !takes_bootstrap_port(worker_type) {
            return Err(format!(
                "bootstrap_port applies only to encode and prefill workers, not {worker_type}"
            ));
        }

        let discovery_id = match self.id {
            Some(id) if id.is_empty() => return Err("id must not be empty".to_string()),
            Some(id) => id,
            // Not `endpoint.key()`: the key keeps any password in the URL, and the id is
            // written to a label anyone can read.
            None => endpoint.redacted(),
        };

        Ok(DiscoveredWorker {
            discovery_id,
            endpoint,
            worker_type,
            bootstrap_port: self.bootstrap_port,
            model_id_override: self.model_id,
            kv_connector: self.kv_connector,
            kv_role: self.kv_role,
            kv_engine_id: self.kv_engine_id,
            pairing_protocol: None,
            transport_tag: None,
            expected_pool_tls_digest: None,
            compat_labels: BTreeMap::new(),
        })
    }
}

fn takes_bootstrap_port(worker_type: WorkerType) -> bool {
    matches!(worker_type, WorkerType::Encode | WorkerType::Prefill)
}

#[cfg(test)]
fn parse_manifest(bytes: &[u8], roles: Roles) -> Result<Vec<DiscoveredWorker>, String> {
    parse_manifest_under(bytes, roles, DoorSettings::default(), |_| {})
}

fn parse_manifest_under(
    bytes: &[u8],
    roles: Roles,
    door: DoorSettings,
    stamp: impl Fn(&mut WorkerSpec),
) -> Result<Vec<DiscoveredWorker>, String> {
    let ManifestVersion { version } = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    if version != MANIFEST_VERSION {
        return Err(format!(
            "unsupported version {version}; this gateway reads version {MANIFEST_VERSION}"
        ));
    }
    let manifest: Manifest = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;

    let mut workers = Vec::with_capacity(manifest.workers.len());
    let mut ids = HashSet::new();
    let mut endpoints: HashMap<EndpointKey, String> = HashMap::new();
    for (index, record) in manifest.workers.into_iter().enumerate() {
        let worker = record
            .into_worker(roles, door)
            .map_err(|reason| format!("workers[{index}]: {reason}"))?;
        let mut probe = WorkerSpec::new(worker.endpoint.render());
        stamp(&mut probe);
        if let Err(reason) = probe.check_key() {
            return Err(format!("workers[{index}]: {reason}"));
        }
        if !ids.insert(worker.discovery_id.clone()) {
            let defaulted = worker.discovery_id == worker.endpoint.redacted()
                && !endpoints.contains_key(&worker.endpoint.key());
            return Err(format!(
                "workers[{index}]: duplicate id '{}'{}",
                worker.discovery_id,
                if defaulted {
                    " (the default id, the address with its userinfo masked; set an explicit id)"
                } else {
                    ""
                }
            ));
        }
        if let Some(other) = endpoints.insert(worker.endpoint.key(), worker.discovery_id.clone()) {
            return Err(format!(
                "workers[{index}]: '{}' and '{other}' name the same endpoint {}",
                worker.discovery_id,
                worker.endpoint.redacted()
            ));
        }
        workers.push(worker);
    }
    Ok(workers)
}

#[derive(Debug, thiserror::Error)]
enum ManifestError {
    #[error("cannot read discovery manifest {path}: {source}")]
    Unreadable {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid discovery manifest {path}: {reason}")]
    Invalid { path: String, reason: String },
}

impl SnapshotError for ManifestError {
    fn metric_reason(&self) -> &'static str {
        match self {
            Self::Unreadable { .. } => series::SNAPSHOT_ERROR_UNREADABLE,
            Self::Invalid { .. } => series::SNAPSHOT_ERROR_INVALID,
        }
    }
}

async fn read_manifest(
    config: &FileProviderConfig,
    door: DoorSettings,
    host: &dyn DiscoveryHost,
) -> Result<DesiredState, ManifestError> {
    let path = || config.path.display().to_string();
    let bytes =
        tokio::fs::read(&config.path)
            .await
            .map_err(|source| ManifestError::Unreadable {
                path: path(),
                source,
            })?;
    let workers = parse_manifest_under(&bytes, config.roles, door, |spec| host.stamp(spec))
        .map_err(|reason| ManifestError::Invalid {
            path: path(),
            reason,
        })?;
    Ok(DesiredState::from_workers(workers))
}

const REWATCH: Duration = Duration::from_secs(1);

/// The tick stays because a change notification can be lost or never come, such as a manifest
/// behind a symlink or on a network filesystem.
pub(super) fn start_file_discovery(
    config: FileProviderConfig,
    host: Arc<dyn DiscoveryHost>,
) -> task::JoinHandle<()> {
    info!(
        "Starting file service discovery | manifest: {} | reread on change and every {}s",
        config.path.display(),
        config.check_interval.as_secs_f64()
    );

    #[expect(
        clippy::disallowed_methods,
        reason = "worker discovery runs for the lifetime of the server; shutdown aborts the handle"
    )]
    let handle = task::spawn(FileDiscovery::new(config, host).run());

    handle
}

struct FileDiscovery {
    config: FileProviderConfig,
    host: Arc<dyn DiscoveryHost>,
    wake: mpsc::Sender<()>,
    woken: mpsc::Receiver<()>,
    watch: Option<DirectoryWatch>,
    warned: bool,
    last_good: LastGood,
}

/// Timers are held across passes: a rewatch timer rebuilt every pass would never fire under a check
/// interval no longer than [`REWATCH`].
struct Timers {
    tick: time::Interval,
    rewatch: time::Interval,
}

impl Timers {
    fn new(check_interval: Duration) -> Self {
        let mut tick = time::interval(check_interval);
        tick.set_missed_tick_behavior(time::MissedTickBehavior::Delay);
        let mut rewatch = time::interval(REWATCH);
        rewatch.set_missed_tick_behavior(time::MissedTickBehavior::Delay);
        Self { tick, rewatch }
    }
}

impl FileDiscovery {
    fn new(config: FileProviderConfig, host: Arc<dyn DiscoveryHost>) -> Self {
        let (wake, woken) = mpsc::channel(1);
        let last_good = LastGood::new(
            DiscoveryKind::File,
            format!("Discovery manifest {}", config.path.display()),
            "manifest",
        );
        Self {
            config,
            host,
            wake,
            woken,
            watch: None,
            warned: false,
            last_good,
        }
    }

    async fn run(mut self) {
        let mut timers = Timers::new(self.config.check_interval);
        self.start_watch(&mut timers);
        loop {
            self.pass(&mut timers).await;
        }
    }

    async fn pass(&mut self, timers: &mut Timers) {
        if !self.next_pass(timers).await {
            return;
        }
        self.rewatch_if_lost(timers);
        let started_at = time::Instant::now();
        self.reread().await;
        self.last_good
            .reconcile(self.host.as_ref(), started_at)
            .await;
    }

    async fn next_pass(&mut self, timers: &mut Timers) -> bool {
        tokio::select! {
            _ = timers.tick.tick() => true,
            Some(()) = self.woken.recv() => {
                settle(&mut self.woken).await;
                true
            }
            _ = timers.rewatch.tick(), if self.watch.is_none() => {
                self.start_watch(timers);
                self.watch.is_some()
            }
        }
    }

    fn rewatch_if_lost(&mut self, timers: &mut Timers) {
        if self.watch.as_ref().is_some_and(DirectoryWatch::is_lost) {
            warn!(
                "The directory of discovery manifest {} was removed or moved; watching it again once it exists",
                self.config.path.display()
            );
            self.warned = true;
            self.start_watch(timers);
        }
    }

    fn start_watch(&mut self, timers: &mut Timers) {
        self.watch = match DirectoryWatch::of_file(&self.config.path, self.wake.clone()) {
            Ok(watch) => {
                if self.warned {
                    info!(
                        "Watching discovery manifest {} for changes",
                        self.config.path.display()
                    );
                    self.warned = false;
                }
                Some(watch)
            }
            Err(error) => {
                if !self.warned {
                    warn!(
                        "Cannot watch discovery manifest {} ({error}); rereading every {}s, and retrying the watch every {}s",
                        self.config.path.display(),
                        self.config.check_interval.as_secs_f64(),
                        REWATCH.as_secs_f64()
                    );
                    self.warned = true;
                }
                timers.rewatch.reset();
                None
            }
        };
    }

    async fn reread(&mut self) {
        let door = DoorSettings::default().with_grpcs(self.host.supports_grpcs());
        self.last_good
            .update(read_manifest(&self.config, door, self.host.as_ref()).await);
    }
}

#[cfg(test)]
#[path = "../tests/unit/file/tests.rs"]
mod tests;
