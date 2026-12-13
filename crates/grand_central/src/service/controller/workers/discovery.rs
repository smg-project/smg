//! The elected controller's discovery task. The election wakes it, and
//! the fence tells it which term the replica leads under. A lead the
//! election renews no more ends by the fence's clock, with no further word.
//!
//! What a pass finds is registered through the host's job queue, and what
//! its source lists no more is removed through it ([`jobs`]).
//!
//! While the replica leads, the rows a discovery made state their event
//! signal again behind each generation that enters ([`event_signal`]).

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

/// The selected worker discovery provider, the credential it stamps, the
/// client identity its workers are dialed with and how long a worker that
/// is still starting is waited for.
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

    /// The settings with `dial`: the client identity and the private CAs
    /// the replica dials a found worker with.
    pub(super) fn dialing_with(mut self, dial: ClientTls) -> Self {
        self.0.dial = dial;
        self
    }

    /// The settings with `timing`: how long the replica waits for a found
    /// worker that is still starting. Settings that state none wait as a
    /// gateway that states none does.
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

    /// What the replica's start gives for the workers its discovery finds:
    /// the worker key, and HTTP clients that present the client identity
    /// and trust the private CAs. The replica's holder hands them to the
    /// object of each such worker's row.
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

/// Worker discovery under the controller: the provider runs while this replica leads.
pub(crate) struct Discovery {
    settings: RuntimeDiscoveryConfig,
    host: Arc<Host>,
    fence: Arc<Fence>,
    /// The host of the queue the provider's passes ask, where this replica
    /// registers what they find ([`Self::registering`]). The queue holds it
    /// weakly, so the discovery keeps it.
    _jobs: Option<Arc<Jobs>>,
    /// What states the event signal of this discovery's rows again while
    /// the replica leads, beside the document door's word of each
    /// generation that enters ([`Self::restating`]).
    signals: Option<(EventSignals, watch::Receiver<u64>)>,
}

impl Discovery {
    /// The discovery of a replica that registers what its passes find. The
    /// host reads the registry of `objects`, and its queue runs each job
    /// with the store's write at `door` ([`Jobs`]): the door reads the term
    /// this replica leads under at each write. `overload` is the default
    /// overload thresholds the replica's start states, which a registration's
    /// own object states too.
    ///
    /// A configured worker key is stamped on each worker a pass finds, so
    /// its registration calls the worker with it. No row holds the key:
    /// the replica's holder hands it to the object of each row a
    /// discovery made
    /// ([`WorkerObjects::stating`](super::worker_objects::WorkerObjects::stating)),
    /// on the replica that found the worker and on every other one that
    /// was started with the key.
    ///
    /// A registration dials its worker with the client identity and the
    /// private CAs of the start, where it gave any, and so does the object
    /// of each row a discovery made. A certificate and a key that make no
    /// identity are refused here, under the certificate's flag.
    ///
    /// A registration waits for a worker that is still starting as the
    /// settings' timing says: the start's three timing flags, or a
    /// gateway's defaults.
    ///
    /// The last pair is the replica's store, whose generation in force says
    /// what each row asks, and the document door's word of each generation
    /// that enters. Behind each, while the replica leads, the rows a
    /// discovery made state their event signal again at `door`
    /// ([`EventSignals`]).
    pub(crate) fn registering(
        settings: &DiscoverySettings,
        objects: &Arc<Objects<Members>>,
        door: Arc<dyn MembershipWriter>,
        fence: Arc<Fence>,
        overload: OverloadThresholds,
        (store, entered): (&Arc<MemoryStore>, watch::Receiver<u64>),
    ) -> Result<Self, ConfigError> {
        let host = Arc::new(Host::new(
            Arc::clone(objects.registry()),
            settings.credential().cloned(),
        ));
        // A client is built here from the start's identity and CAs, before
        // a pass runs: a certificate and a key that make no identity are
        // refused. Each CA file was held to its kind where it was read.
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

    /// The queue the provider's passes ask, for the replica's probe loop:
    /// a worker that comes into service is asked of it
    /// ([`Prober::asking`](super::worker_objects::Prober::asking)).
    pub(crate) fn queue(&self) -> Option<Arc<dyn WorkerJobs>> {
        self.host.queue()
    }

    /// States the event signal of this discovery's rows again, for as long
    /// as it is polled: now, and behind each generation that enters, and
    /// once more behind each of those, the provider's check interval later
    /// ([`EventSignals::run`]). The task polls it while the replica leads
    /// under one term. A discovery that registers nothing states none.
    async fn restating(&self) -> Infallible {
        match &self.signals {
            Some((signals, entered)) => {
                let (_, interval) = self.provider();
                signals.run(entered.clone(), interval).await
            }
            None => future::pending().await,
        }
    }

    /// Runs the provider while this replica leads, until the stop. The
    /// election's own end closes `standing`: the provider ends there, and
    /// the task still stays until the stop, as the serve's other tasks do.
    pub(crate) async fn run(
        &self,
        standing: watch::Receiver<ElectionObservation>,
        stop: watch::Receiver<bool>,
    ) {
        let start = || start_service_discovery(self.settings.clone(), self.host.clone());
        self.run_with(standing, stop, start).await;
    }

    /// [`Discovery::run`] over `start`, the start of the provider.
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
        // The term whose provider ended by itself: its next start waits the
        // check interval first, as a failed start does.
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
            // The rows' event signal, stated again while the term lasts:
            // it is dropped where the term's provider is.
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
                    // The pause is owed once, to the start behind the end.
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
                    // A provider that stops by itself would leave the
                    // workers as they stood: it is said and started again.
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
        // The election's watch closed: its thread is gone, and the serve
        // says so itself. No provider runs here. The task stays until the
        // stop, so the serve does not read its end as a stopped listener.
        stopped.await;
    }

    fn leader_term(&self) -> Option<u64> {
        self.fence.leader_term(Instant::now())
    }

    /// The provider's name in the logs and its check interval.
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

    /// Waits for the election's next word, or for `turn`, the instant the
    /// clock alone turns the fence's answer: a lead the election renews no
    /// more ends there with no word. Returns whether the watch is still
    /// open.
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
            // One read of the fence gives the term and its next turn. No
            // release and no end of the window falls between the two, so a
            // lead always comes with the instant to sleep to.
            let (leads, turn) = self.fence.term_and_turn(Instant::now());
            if leads != Some(term) {
                return true;
            }
            if !Self::turned(turn, standing).await {
                return false;
            }
        }
    }

    /// Starts the provider while the replica leads under `term`. A start
    /// that fails is said and tried again after the check interval, and
    /// `paused` holds the first try back by the same interval.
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

/// What the provider's start returns: its task, or why it did not start.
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
