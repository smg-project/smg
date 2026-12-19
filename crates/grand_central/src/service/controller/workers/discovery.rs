//! The election wakes discovery. The fence determines the leader's term and expires
//! an unrenewed lead even without a notification.
//!
//! While leading, the replica queues registrations and removals through [`jobs`] as
//! workers appear in or disappear from the source. See [`event_signal`] for how each new
//! generation restates the cache-event signal of discovered rows.

mod event_signal;
mod flags;
mod host;
mod jobs;

use std::{
    convert::Infallible,
    error::Error,
    fmt,
    future::{self, Future},
    sync::Arc,
    time::{Duration, Instant},
};

use smg_service_discovery::{
    start_service_discovery, DiscoveryConfig, ModelIdSource, Roles, RuntimeDiscoveryConfig,
    DEFAULT_DISCOVERY_CHECK_INTERVAL_SECS,
};
use smg_worker::{health::overload::OverloadThresholds, jobs::WorkerJobs, worker::HttpPoolConfig};
use tokio::{sync::watch, task::JoinHandle, time};
use tracing::error;

pub(in crate::service::controller) use self::flags::DiscoveryFlags;
use self::{
    event_signal::EventSignals,
    flags::{refuse, refuse_settings, ClientTls, Credential, StartTiming},
    host::Host,
    jobs::Jobs,
};
use super::{
    super::{readiness::reached, replication::election::ElectionObservation, ConfigError},
    worker_objects::FoundDial,
};
use crate::{
    service::elector::Fence,
    store::MemoryStore,
    worker_host::{Members, MembershipWriter, Objects},
};

/// Discovery provider, worker key, client TLS settings and worker startup timing.
#[derive(Clone)]
pub struct DiscoverySettings(Box<Settings>);

#[derive(Clone)]
struct Settings {
    config: DiscoveryConfig,
    roles: Roles,
    runtime: RuntimeDiscoveryConfig,
    credential: Option<Credential>,
    dial: ClientTls,
    timing: StartTiming,
}

impl DiscoverySettings {
    pub(super) fn new(
        config: DiscoveryConfig,
        roles: Option<Roles>,
        credential: Option<Credential>,
    ) -> Result<Self, ConfigError> {
        // Providers that need roles take regular workers by default.
        let roles = roles.unwrap_or(Roles::Regular);
        let runtime = RuntimeDiscoveryConfig::from_config(&config, Some(roles))
            .map_err(|error| refuse_settings(&config, roles, error))?;
        Ok(Self(Box::new(Settings {
            config,
            roles,
            runtime,
            credential,
            dial: ClientTls::default(),
            timing: StartTiming::default(),
        })))
    }

    /// Client identity and private CAs for connections to discovered workers.
    pub(super) fn dialing_with(mut self, dial: ClientTls) -> Self {
        self.0.dial = dial;
        self
    }

    /// Registration waits for starting workers according to the three startup flags.
    /// Omitted values use the gateway's defaults.
    pub(super) fn starting_by(mut self, timing: StartTiming) -> Self {
        self.0.timing = timing;
        self
    }

    pub(super) fn timing(&self) -> StartTiming {
        self.0.timing
    }

    pub(in crate::service::controller) fn decision_flags(&self) -> serde_json::Value {
        use serde_json::json;

        let provider = match (&self.0.config, self.runtime()) {
            (_, RuntimeDiscoveryConfig::Consul(consul)) => {
                json!(["consul", consul.catalog_settings()])
            }
            (DiscoveryConfig::File(file), _) => {
                // The provider opens a relative path from the working directory.
                let path = std::path::absolute(&file.path).unwrap_or_else(|_| file.path.clone());
                json!([
                    "file",
                    path.as_os_str().as_encoded_bytes(),
                    file.check_interval_secs
                ])
            }
            (DiscoveryConfig::Kubernetes(pods), _) => {
                let mut pods = pods.clone();
                // `namespace` and `NAMESPACE` name one source.
                pods.model_id_source = pods
                    .model_id_source
                    .as_deref()
                    .and_then(|source| ModelIdSource::parse(source).ok())
                    .map(|source| format!("{source:?}"));
                json!(DiscoveryConfig::Kubernetes(pods))
            }
            (DiscoveryConfig::Slurm(jobs), _) => {
                let mut jobs = jobs.clone();
                // Slurm matches accounts in any case.
                jobs.account = jobs.account.map(|account| account.to_ascii_lowercase());
                for names in [
                    &mut jobs.job_names,
                    &mut jobs.encode_job_names,
                    &mut jobs.prefill_job_names,
                    &mut jobs.decode_job_names,
                ] {
                    names.sort_unstable();
                    names.dedup();
                }
                json!(DiscoveryConfig::Slurm(jobs))
            }
            (other, _) => json!(other),
        };
        json!([provider, self.0.roles as u8, self.timing()])
    }

    pub(in crate::service::controller) fn runtime(&self) -> &RuntimeDiscoveryConfig {
        &self.0.runtime
    }

    pub(in crate::service::controller) fn credential(&self) -> Option<&Credential> {
        self.0.credential.as_ref()
    }

    /// Discovery rows never store the worker key. Even for rows registered elsewhere,
    /// each replica supplies worker objects with its own key and HTTP clients if configured.
    /// The clients present any configured identity and trust any supplied private CAs.
    pub(in crate::service::controller) fn found_dial(&self) -> FoundDial {
        let dial = &self.0.dial;
        FoundDial {
            credential: self.credential().map(|key| key.value().to_owned()),
            clients: (!dial.is_empty()).then(|| Arc::new(jobs::clients(dial))),
        }
    }
}

impl fmt::Debug for DiscoverySettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DiscoverySettings")
            .field("runtime", self.runtime())
            .field("roles", &self.0.roles)
            .field("credential", &self.credential())
            .field("dial", &self.0.dial)
            .field("timing", &self.0.timing)
            .finish()
    }
}

impl PartialEq for DiscoverySettings {
    fn eq(&self, other: &Self) -> bool {
        // Compare the supplied settings. Some providers resolve environment
        // and file values into private runtime fields.
        self.0.config == other.0.config
            && self.0.roles == other.0.roles
            && self.0.credential == other.0.credential
            && self.0.dial == other.0.dial
            && self.0.timing == other.0.timing
    }
}

impl Eq for DiscoverySettings {}

pub(crate) struct Discovery {
    settings: RuntimeDiscoveryConfig,
    host: Arc<Host>,
    fence: Arc<Fence>,
    /// Keep the queue's host alive because the queue holds only a weak reference.
    _jobs: Option<Arc<Jobs>>,
    signals: Option<(EventSignals, watch::Receiver<u64>)>,
}

impl Discovery {
    /// The host reads the registry and its rows in `objects`. At each write `door` checks which
    /// term this replica leads. Registration objects use its default `overload` thresholds.
    /// Each registration uses the worker key, client identity and private CAs supplied
    /// at startup, if any (see [`DiscoverySettings::found_dial`] for worker objects).
    ///
    /// `store` supplies the active generation. The document door signals each new
    /// generation through `entered` for [`EventSignals::run`].
    pub(crate) fn registering(
        settings: &DiscoverySettings,
        objects: &Arc<Objects<Members>>,
        door: Arc<dyn MembershipWriter>,
        fence: Arc<Fence>,
        overload: OverloadThresholds,
        (store, entered): (&Arc<MemoryStore>, watch::Receiver<u64>),
    ) -> Result<Self, ConfigError> {
        let host = Arc::new(Host::new(
            Arc::clone(objects),
            settings.credential().cloned(),
        ));
        // Reject an invalid identity under the certificate flag before the first pass.
        // CA files were checked when read.
        let dial = &settings.0.dial;
        if !dial.is_empty() {
            jobs::clients(dial)
                .get(&HttpPoolConfig::default(), false)
                .map_err(|reason| refuse(dial.flag(), reason))?;
        }
        let signals = EventSignals::new(objects, store, Arc::clone(&door));
        let timing = settings.timing();
        let jobs =
            Jobs::new(objects, door, overload, timing, dial, host.owed()).map_err(|error| {
                refuse(
                    "--discovery-provider",
                    format!("the jobs of a pass do not run: {error}"),
                )
            })?;
        // A host made here has no queue yet: it takes this one.
        let _first = host.set_jobs(jobs.queue());
        Ok(Self {
            settings: settings.runtime().clone(),
            host,
            fence,
            _jobs: Some(jobs),
            signals: Some((signals, entered)),
        })
    }

    /// The probe loop requests label refreshes here when workers return to service.
    pub(crate) fn queue(&self) -> Option<Arc<dyn WorkerJobs>> {
        self.host.queue()
    }

    /// Discovery without registration skips the passes described in [`EventSignals::run`].
    async fn restating(&self) -> Infallible {
        match &self.signals {
            Some((signals, entered)) => {
                let (_, interval) = self.provider();
                signals.run(entered.clone(), interval).await
            }
            None => future::pending().await,
        }
    }

    /// Run the provider only while leading. Closing the election watch stops the
    /// provider, but the discovery task waits for shutdown.
    pub(crate) async fn run(
        &self,
        standing: watch::Receiver<ElectionObservation>,
        stop: watch::Receiver<bool>,
    ) {
        let start = || start_service_discovery(self.settings.clone(), self.host.clone());
        self.run_with(standing, stop, start).await;
    }

    async fn run_with<F>(
        &self,
        mut standing: watch::Receiver<ElectionObservation>,
        mut stop: watch::Receiver<bool>,
        start: impl Fn() -> F + Send + Sync,
    ) where
        F: Future<Output = Started> + Send,
    {
        let (provider, _) = self.provider();
        let stopped = async {
            let _ = stop.wait_for(|stop| *stop).await;
        };
        tokio::pin!(stopped);
        // After a spontaneous exit, delay the next start by one check interval in the same term.
        let mut ended = None;
        loop {
            let (leads, turn) = self.fence.term_and_turn(Instant::now());
            let Some(term) = leads else {
                tokio::select! {
                    () = &mut stopped => return,
                    open = Self::turned(turn, &mut standing) => {
                        if !open {
                            break;
                        }
                    }
                }
                continue;
            };

            // The watch can skip a loss followed by a take. A new term
            // ends the old provider even when both reads find a leader.
            let left = self.left(term, &mut standing);
            tokio::pin!(left);
            let restating = self.restating();
            tokio::pin!(restating);
            let mut task = tokio::select! {
                biased;
                () = &mut stopped => return,
                open = &mut left => {
                    if !open {
                        break;
                    }
                    continue;
                }
                started = self.start(term, &start, ended == Some(term)) => {
                    let Some(task) = started else {
                        continue;
                    };
                    ended = None;
                    task
                }
                never = &mut restating => match never {},
            };
            let open = tokio::select! {
                biased;
                () = &mut stopped => None,
                open = &mut left => Some(open),
                never = &mut restating => match never {},
                end = &mut task.0 => {
                    // Without a restart, the worker list could go stale.
                    match end {
                        Ok(()) => error!(
                            provider,
                            "worker discovery ended by itself and starts again after the check interval"
                        ),
                        Err(error) => error!(
                            provider,
                            %error,
                            "worker discovery failed and starts again after the check interval"
                        ),
                    }
                    ended = Some(term);
                    continue;
                }
            };
            task.0.abort();
            let _ = (&mut task.0).await;
            match open {
                None => return,
                Some(true) => {}
                Some(false) => break,
            }
        }
        // The server reports the election's exit itself. Returning here would look
        // like a stopped listener.
        stopped.await;
    }

    fn leader_term(&self) -> Option<u64> {
        self.fence.leader_term(Instant::now())
    }

    fn provider(&self) -> (&'static str, Duration) {
        match &self.settings {
            RuntimeDiscoveryConfig::Kubernetes(config) => ("kubernetes", config.check_interval),
            RuntimeDiscoveryConfig::File(config) => ("file", config.check_interval),
            RuntimeDiscoveryConfig::Slurm(config) => ("slurm", config.check_interval),
            RuntimeDiscoveryConfig::Consul(config) => ("consul", config.check_interval),
            // The enum is open to providers this build does not hold.
            _ => (
                "other",
                Duration::from_secs(DEFAULT_DISCOVERY_CHECK_INTERVAL_SECS),
            ),
        }
    }

    /// A clock turn can change the fence's answer without an election update.
    /// Returns false if the watch reports closure.
    async fn turned(
        turn: Option<Instant>,
        standing: &mut watch::Receiver<ElectionObservation>,
    ) -> bool {
        tokio::select! {
            changed = standing.changed() => changed.is_ok(),
            () = reached(turn) => true,
        }
    }

    /// Waits for a different term, returning whether the watch is still open.
    async fn left(&self, term: u64, standing: &mut watch::Receiver<ElectionObservation>) -> bool {
        loop {
            // Read the term and its deadline together. A release or window expiry
            // between reads could leave a leader with no wake-up time.
            let (leads, turn) = self.fence.term_and_turn(Instant::now());
            if leads != Some(term) {
                return true;
            }
            if !Self::turned(turn, standing).await {
                return false;
            }
        }
    }

    /// Retry failed starts at the check interval while leading under `term`.
    /// `paused` delays the first attempt by one interval too.
    async fn start<F>(
        &self,
        term: u64,
        start: impl Fn() -> F + Send,
        mut paused: bool,
    ) -> Option<ProviderTask>
    where
        F: Future<Output = Started> + Send,
    {
        let (provider, interval) = self.provider();
        loop {
            if paused {
                time::sleep(interval).await;
            }
            if self.leader_term() != Some(term) {
                return None;
            }
            match start().await {
                Ok(task) => return Some(ProviderTask(task)),
                Err(error) => error!(provider, %error, "worker discovery could not start"),
            }
            paused = true;
        }
    }
}

type Started = Result<JoinHandle<()>, Box<dyn Error + Send + Sync>>;

/// If the serve is cancelled, its provider must stop with it.
struct ProviderTask(JoinHandle<()>);

impl Drop for ProviderTask {
    fn drop(&mut self) {
        self.0.abort();
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/service/controller/workers/discovery/tests.rs"]
mod tests;
