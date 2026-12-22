use std::collections::{BTreeMap, HashMap, HashSet};

use openai_protocol::worker::{WorkerSpec, WorkerStatus};
use smg_worker::{
    identity::{
        basic::ConnectionMode,
        endpoint::{Endpoint, EndpointKey},
    },
    jobs::{WorkerJobAsker, WorkerRegistrationMode},
    registry::{WorkerId, WorkerOrigin},
    UNKNOWN_MODEL_ID,
};
use tokio::time;
use tracing::{error, info, warn};

use super::{
    host::DiscoveryHost,
    provider::{DiscoveredWorker, DiscoveryKind},
    series,
};

/// Reserved for discovery provenance: only this module writes labels under it.
pub const DISCOVERY_LABEL_PREFIX: &str = "smg.ai/discovery-";
pub use smg_worker::labels::DISCOVERY_PROVIDER_LABEL;
/// The label that holds the provider's stable identity for the worker instance.
pub const DISCOVERY_ID_LABEL: &str = "smg.ai/discovery-id";
/// The label that holds a BLAKE3 fingerprint of the `DiscoveredWorker` a worker came from.
pub const DISCOVERY_SPEC_HASH_LABEL: &str = "smg.ai/discovery-spec-hash";

#[derive(Debug, Default, PartialEq)]
pub(super) struct DesiredState {
    pub(super) workers: BTreeMap<EndpointKey, DiscoveredWorker>,
}

impl DesiredState {
    pub(super) fn from_workers(workers: impl IntoIterator<Item = DiscoveredWorker>) -> Self {
        let mut state = Self::default();
        for worker in workers {
            state.workers.entry(worker.endpoint.key()).or_insert(worker);
        }
        state
    }
}

#[derive(Debug, Clone)]
pub(super) struct OwnedWorker {
    pub(super) worker_id: WorkerId,
    /// `None` if missing, not `""`: a provider may publish an empty id, which an unlabelled worker
    /// would then match forever.
    pub(super) discovery_id: Option<String>,
    pub(super) spec_hash: Option<String>,
    pub(super) endpoint: Endpoint,
    /// Revision guard for removal: a concurrently replaced worker is skipped
    /// and re-evaluated on the next pass instead of removed blindly.
    pub(super) revision: u64,
    pub(super) drain: Drain,
    /// True when the worker was somehow registered under [`UNKNOWN_MODEL_ID`].
    /// Such an entry is never routable to a real model pool, so the reconciler
    /// removes it with guards first and defers re-registration until removal
    /// completes (avoiding concurrent removal/addition and plain-to-DP shape
    /// conflicts).
    pub(super) model_id_unknown: bool,
}

/// What a removal in flight means for an owned worker.
///
/// `Final` marks a worker an addition must not bring back: the registration workflow does
/// not activate a ZMQ worker (it waits for the worker's connect signal), and a `DELETE`
/// holds the worker's own URL (a DP rank's carries its rank) and removes what stands there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Drain {
    None,
    Reclaimable,
    Final,
}

/// DP ranks collapse to one endpoint but hold independent revisions, so a single scalar guard would
/// leave some ranks registered.
#[derive(Debug, Clone)]
pub(super) struct RemovalTarget {
    pub(super) endpoint: Endpoint,
    pub(super) discovery_id: Option<String>,
    pub(super) guards: Vec<(WorkerId, u64)>,
}

fn owned_workers(host: &dyn DiscoveryHost, kind: DiscoveryKind) -> Vec<OwnedWorker> {
    let jobs = host.jobs();
    host.workers()
        .into_iter()
        .filter_map(|(worker_id, worker)| {
            if host.origin_of(&worker_id) != Some(WorkerOrigin::Local) {
                return None;
            }
            let labels = &worker.metadata().spec.labels;
            if labels.get(DISCOVERY_PROVIDER_LABEL).map(String::as_str) != Some(kind.as_label()) {
                return None;
            }
            let discovery_id = labels.get(DISCOVERY_ID_LABEL).cloned();
            let spec_hash = labels.get(DISCOVERY_SPEC_HASH_LABEL).cloned();
            let endpoint = match Endpoint::parse_with_rank(worker.url()) {
                Ok((endpoint, _)) => endpoint,
                Err(e) => {
                    warn!(
                        worker_id = %worker_id.as_str(),
                        worker_url = %worker.redacted_url(),
                        error = %e,
                        "Skipping discovery-owned worker with an unparsable address"
                    );
                    return None;
                }
            };
            let drain = if worker.status() != WorkerStatus::Draining {
                Drain::None
            } else if *worker.connection_mode() == ConnectionMode::Zmq
                || jobs
                    .as_ref()
                    .is_some_and(|jobs| jobs.job_in_flight(worker.url()))
            {
                Drain::Final
            } else {
                Drain::Reclaimable
            };
            Some(OwnedWorker {
                worker_id,
                discovery_id,
                spec_hash,
                endpoint,
                revision: worker.revision(),
                drain,
                model_id_unknown: worker.model_id() == UNKNOWN_MODEL_ID,
            })
        })
        .collect()
}

#[derive(Debug, Default)]
pub(super) struct ReconcileActions {
    pub(super) add: Vec<DiscoveredWorker>,
    pub(super) remove: Vec<RemovalTarget>,
}

/// A same-instance worker with stale configuration is removed only as a leftover beside a
/// registration with the published configuration; else the Upsert replaces it in place, as a
/// removal would later delete the updated worker at that URL.
pub(super) fn compute_actions(
    desired: &DesiredState,
    registered: &[OwnedWorker],
) -> ReconcileActions {
    let mut actions = ReconcileActions::default();

    let fingerprints: HashMap<&EndpointKey, String> = desired
        .workers
        .iter()
        .map(|(key, worker)| (key, worker.fingerprint()))
        .collect();

    let mut has_current: HashSet<EndpointKey> = HashSet::new();
    let mut draining: HashSet<EndpointKey> = HashSet::new();
    let mut leaving: HashSet<EndpointKey> = HashSet::new();
    let mut defer_add: HashSet<EndpointKey> = HashSet::new();
    let mut not_current: Vec<(EndpointKey, &OwnedWorker, bool)> = Vec::new();
    for worker in registered {
        let key = worker.endpoint.key();
        match desired.workers.get(&key) {
            Some(published)
                if worker.discovery_id.as_deref() == Some(published.discovery_id.as_str()) =>
            {
                if worker.model_id_unknown {
                    if worker.drain == Drain::Final {
                        leaving.insert(key);
                    } else {
                        // An unknown-model worker carries no real model traffic and
                        // may hold a stale shape (e.g. plain vs. DP-ranked) that an
                        // in-place Upsert cannot replace. Schedule a guarded removal
                        // first and defer the replacement add until removal finishes.
                        defer_add.insert(key.clone());
                        not_current.push((key, worker, false));
                    }
                } else if worker.spec_hash.as_deref() == fingerprints.get(&key).map(String::as_str)
                {
                    match worker.drain {
                        Drain::None => has_current.insert(key),
                        Drain::Reclaimable => draining.insert(key),
                        Drain::Final => leaving.insert(key),
                    };
                } else {
                    not_current.push((key, worker, true));
                }
            }
            _ => not_current.push((key, worker, false)),
        }
    }
    // The ranks of a DP group share one endpoint, and its add is what puts a
    // draining rank back: a sibling the drain did not mark must not hide it.
    has_current.retain(|key| !draining.contains(key));
    has_current.extend(leaving);

    let mut remove_by_key: HashMap<EndpointKey, RemovalTarget> = HashMap::new();
    for (key, worker, same_instance) in not_current {
        if same_instance && !has_current.contains(&key) {
            continue;
        }
        remove_by_key
            .entry(key)
            .or_insert_with(|| RemovalTarget {
                endpoint: worker.endpoint.clone(),
                discovery_id: worker.discovery_id.clone(),
                guards: Vec::new(),
            })
            .guards
            .push((worker.worker_id.clone(), worker.revision));
    }
    actions.remove = remove_by_key.into_values().collect();
    actions
        .remove
        .sort_unstable_by_key(|target| target.endpoint.key());
    for target in &mut actions.remove {
        target
            .guards
            .sort_unstable_by(|a, b| a.0.as_str().cmp(b.0.as_str()));
    }

    for (key, worker) in &desired.workers {
        if !has_current.contains(key) && !defer_add.contains(key) {
            actions.add.push(worker.clone());
        }
    }
    actions
}

fn build_worker_spec(
    worker: &DiscoveredWorker,
    kind: DiscoveryKind,
    host: &dyn DiscoveryHost,
) -> WorkerSpec {
    let mut spec = WorkerSpec::new(worker.endpoint.render());
    spec.worker_type = worker.worker_type;
    spec.bootstrap_port = worker.bootstrap_port;
    for (key, value) in &worker.compat_labels {
        if key.starts_with(DISCOVERY_LABEL_PREFIX) {
            warn!(
                label = %key,
                "Ignoring a provider label under the reserved discovery prefix"
            );
            continue;
        }
        spec.labels.insert(key.clone(), value.clone());
    }
    spec.labels.insert(
        DISCOVERY_PROVIDER_LABEL.to_string(),
        kind.as_label().to_string(),
    );
    spec.labels
        .insert(DISCOVERY_ID_LABEL.to_string(), worker.discovery_id.clone());
    // Taken from the record, never from this spec, so nothing added here can move it.
    spec.labels
        .insert(DISCOVERY_SPEC_HASH_LABEL.to_string(), worker.fingerprint());
    // A nonblank served_model_name is priority #2 in create_worker's model_id chain.
    // It is stamped without the blanks around it: a model id is matched exactly.
    if let Some(model_id) = worker
        .model_id_override
        .as_deref()
        .map(str::trim)
        .filter(|model_id| !model_id.is_empty())
    {
        spec.labels
            .insert("served_model_name".to_string(), model_id.to_string());
    }
    spec.kv_connector.clone_from(&worker.kv_connector);
    spec.kv_role.clone_from(&worker.kv_role);
    spec.kv_engine_id.clone_from(&worker.kv_engine_id);
    spec.pairing_protocol.clone_from(&worker.pairing_protocol);
    host.stamp(&mut spec);
    spec
}

#[cfg(any(test, feature = "kubernetes"))]
pub(super) fn drop_foreign_addresses(
    desired: &mut DesiredState,
    host: &dyn DiscoveryHost,
    kind: DiscoveryKind,
) {
    if desired.workers.is_empty() {
        return;
    }
    let foreign_keys: HashSet<EndpointKey> = host
        .workers()
        .into_iter()
        .filter_map(|(worker_id, worker)| {
            let is_owned = host.origin_of(&worker_id) == Some(WorkerOrigin::Local)
                && worker
                    .metadata()
                    .spec
                    .labels
                    .get(DISCOVERY_PROVIDER_LABEL)
                    .map(String::as_str)
                    == Some(kind.as_label());
            if is_owned {
                return None;
            }
            Endpoint::parse_with_rank(worker.url())
                .ok()
                .map(|(endpoint, _)| endpoint.key())
        })
        .collect();
    if foreign_keys.is_empty() {
        return;
    }
    desired.workers.retain(|key, worker| {
        if foreign_keys.contains(key) {
            warn!(
                provider = kind.as_label(),
                discovery_id = %worker.discovery_id,
                endpoint = %worker.endpoint.redacted(),
                "Skipping discovered worker because address is already owned by another source"
            );
            series::record_skip(kind.metric_label(), series::DISCOVERY_SKIP_CONFLICT);
            false
        } else {
            true
        }
    });
}

pub(super) async fn reconcile(
    desired: &DesiredState,
    kind: DiscoveryKind,
    host: &dyn DiscoveryHost,
    started_at: time::Instant,
) {
    let registered = owned_workers(host, kind);
    let mut actions = compute_actions(desired, &registered);
    if let Some(jobs) = host.jobs() {
        let mut present: HashSet<_> = registered.iter().map(|w| w.endpoint.key()).collect();
        for target in &actions.remove {
            present.remove(&target.endpoint.key());
        }
        for w in registered.iter().filter(|w| w.drain == Drain::Final) {
            present.remove(&w.endpoint.key());
        }
        let added: HashSet<_> = actions.add.iter().map(|w| w.endpoint.key()).collect();
        for (key, d) in &desired.workers {
            if present.contains(key)
                && !jobs.job_in_flight(&d.endpoint.render())
                && host.take_refresh(key, &d.discovery_id)
                && !added.contains(key)
            {
                actions.add.push(d.clone());
            }
        }
    }

    let desired_count = desired.workers.len();
    if actions.add.is_empty() && actions.remove.is_empty() {
        series::set_workers_discovered(kind.metric_label(), desired_count);
        return;
    }

    let Some(jobs) = host.jobs() else {
        warn!(
            "JobQueue not initialized; deferring {} addition(s), {} removal(s)",
            actions.add.len(),
            actions.remove.len()
        );
        return;
    };

    // One in-flight job per URL: a duplicate removal would find the worker already Draining, skip
    // the settle sleep, and collapse the drain window.
    let in_flight = |url: &str| jobs.job_in_flight(url);
    let removals: Vec<&RemovalTarget> = actions
        .remove
        .iter()
        .filter(|target| !in_flight(&target.endpoint.lookup_form()))
        .collect();
    // A worker listed again is added under the hold of the removal that drains it; a registration's
    // hold is the queue's to refuse.
    let draining: HashSet<EndpointKey> = registered
        .iter()
        .filter(|worker| worker.drain == Drain::Reclaimable)
        .map(|worker| worker.endpoint.key())
        .collect();
    let additions: Vec<&DiscoveredWorker> = actions
        .add
        .iter()
        .filter(|worker| {
            draining.contains(&worker.endpoint.key()) || !in_flight(&worker.endpoint.render())
        })
        .collect();

    if removals.is_empty() && additions.is_empty() {
        series::set_workers_discovered(kind.metric_label(), desired_count);
        return;
    }

    info!(
        "Reconciling workers: {} to add, {} to remove ({} desired)",
        additions.len(),
        removals.len(),
        desired_count
    );

    for target in removals {
        info!(
            "Removing worker {} ({} registration(s), {}): no longer published, a \
             different instance now holds the address, it is a stale registration \
             beside the current one, or it has an unknown model_id",
            target.endpoint.redacted(),
            target.guards.len(),
            target.discovery_id.as_deref().unwrap_or("no discovery id")
        );
        // Scheme-less for a network address so every registered spelling is reached; an IPC
        // endpoint keeps its scheme because its bare socket path would not parse back.
        let removal = jobs.remove_workers_at(
            target.endpoint.lookup_form(),
            target.guards.clone(),
            WorkerJobAsker::Discovery,
        );
        match removal.await {
            Ok(()) => series::record_deregistration(
                kind.metric_label(),
                series::DEREGISTRATION_RECONCILED,
            ),
            Err(e) => error!(
                "Failed to submit worker removal for {}: {}",
                target.endpoint.redacted(),
                e
            ),
        }
    }

    #[cfg(any(test, feature = "kubernetes"))]
    let registered_urls: HashSet<String> =
        if kind == DiscoveryKind::InferencePool && !additions.is_empty() {
            registered
                .iter()
                .map(|worker| worker.endpoint.render())
                .collect()
        } else {
            HashSet::new()
        };

    for worker in additions {
        info!(
            "Registering worker {} ({:?}) as {}",
            worker.endpoint, worker.worker_type, worker.discovery_id
        );
        let spec = build_worker_spec(worker, kind, host);
        // New `InferencePool` URLs register with `CreateOnly` so a concurrent manual `POST
        // /workers` at that exact URL is not overwritten at commit time.
        #[cfg(any(test, feature = "kubernetes"))]
        let registration_mode = if kind == DiscoveryKind::InferencePool
            && !registered_urls.contains(&worker.endpoint.render())
        {
            WorkerRegistrationMode::CreateOnly
        } else {
            WorkerRegistrationMode::Upsert
        };
        #[cfg(not(any(test, feature = "kubernetes")))]
        let registration_mode = WorkerRegistrationMode::Upsert;
        match jobs
            .add_worker_with_pool_tls_digest(
                spec,
                registration_mode,
                WorkerJobAsker::Discovery,
                worker.expected_pool_tls_digest,
            )
            .await
        {
            Ok(true) => {
                series::record_registration(kind.metric_label(), series::REGISTRATION_SUCCESS);
            }
            Ok(false) => info!(
                "Worker {} has a registration in flight; its addition is left to the next pass",
                worker.endpoint
            ),
            Err(e) => {
                error!(
                    "Failed to submit worker addition for {}: {}",
                    worker.endpoint, e
                );
                series::record_registration(kind.metric_label(), series::REGISTRATION_FAILED);
            }
        }
    }

    series::set_workers_discovered(kind.metric_label(), desired_count);
    series::record_sync_duration(kind.metric_label(), started_at.elapsed());
}

#[cfg(test)]
#[path = "../tests/unit/reconciler/tests.rs"]
mod tests;
