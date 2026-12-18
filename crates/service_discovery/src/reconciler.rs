//! Level-triggered worker reconciliation, shared by every discovery provider.
//!
//! Diffs the workers a provider published (as [`DiscoveredWorker`]s, with its
//! [`DiscoveryKind`]) against the registry entries this reconciler owns, and hands the gap
//! to the host's job queue as registrations and removals. Failed or missed work is retried
//! on the next pass by construction.
//!
//! Ownership and matching run on the provenance labels this module stamps on every worker it
//! registers, so nothing here is specific to a provider:
//!
//! - [`DISCOVERY_PROVIDER_LABEL`]: which workers a provider owns.
//! - [`DISCOVERY_ID_LABEL`]: whether an owned worker is still the instance the provider describes.
//! - [`DISCOVERY_SPEC_HASH_LABEL`]: the configuration it was registered with. A worker whose
//!   configuration no longer matches what is published is updated in place.

use std::collections::{BTreeMap, HashMap, HashSet};

use openai_protocol::worker::{WorkerSpec, WorkerStatus};
use smg_worker::{
    identity::{
        basic::ConnectionMode,
        endpoint::{Endpoint, EndpointKey},
    },
    jobs::{WorkerJobAsker, WorkerRegistrationMode},
    registry::{WorkerId, WorkerOrigin},
};
use tokio::time;
use tracing::{error, info, warn};

use super::{
    host::DiscoveryHost,
    provider::{DiscoveredWorker, DiscoveryKind},
    series,
};

/// Reserved for discovery provenance: only this module writes labels under it. A provider's
/// compatibility labels may not, and neither may the worker API (`WorkerService` refuses them).
pub const DISCOVERY_LABEL_PREFIX: &str = "smg.ai/discovery-";
/// Which provider owns the worker: `kubernetes`, `file`, `slurm` or `consul`.
/// Defined in the worker crate, whose health checker reads it.
pub use smg_worker::labels::DISCOVERY_PROVIDER_LABEL;
/// The provider's stable identity for the worker instance.
pub const DISCOVERY_ID_LABEL: &str = "smg.ai/discovery-id";
/// BLAKE3 fingerprint of the `DiscoveredWorker` it was registered from. A
/// change to it updates the worker in place.
pub const DISCOVERY_SPEC_HASH_LABEL: &str = "smg.ai/discovery-spec-hash";

/// What a provider currently publishes, by canonical endpoint.
///
/// A provider publishes only the workers it considers eligible, so the reconciler holds no
/// worker in a "present but not yet addable" state.
#[derive(Debug, Default, PartialEq)]
pub(super) struct DesiredState {
    pub(super) workers: BTreeMap<EndpointKey, DiscoveredWorker>,
}

impl DesiredState {
    /// Index the published workers by canonical endpoint; of two records claiming one
    /// endpoint, the first is kept.
    pub(super) fn from_workers(workers: impl IntoIterator<Item = DiscoveredWorker>) -> Self {
        let mut state = Self::default();
        for worker in workers {
            state.workers.entry(worker.endpoint.key()).or_insert(worker);
        }
        state
    }
}

/// A registry worker this provider owns.
#[derive(Debug, Clone)]
pub(super) struct OwnedWorker {
    /// The registry's id for this registration. A DP group has several under one endpoint;
    /// the removal guard pins each to its own revision.
    pub(super) worker_id: WorkerId,
    /// Read from [`DISCOVERY_ID_LABEL`]; every rank of a DP group carries the same one.
    /// `None` if missing, not `""`: a provider may publish an empty id, which an unlabelled
    /// worker would then match forever.
    pub(super) discovery_id: Option<String>,
    /// Read from [`DISCOVERY_SPEC_HASH_LABEL`]. `None` (label missing) matches nothing, so
    /// such a worker is updated and relabelled.
    pub(super) spec_hash: Option<String>,
    /// The registered address, parsed. Kept whole so a removal can submit a form that parses
    /// back; an IPC [`Endpoint::key`] (a bare socket path) does not.
    pub(super) endpoint: Endpoint,
    /// Revision guard for removal: a concurrently replaced worker is skipped
    /// and re-evaluated on the next pass instead of removed blindly.
    pub(super) revision: u64,
    pub(super) drain: Drain,
}

/// What a removal in flight means for an owned worker.
///
/// `Final` marks a worker an addition must not bring back: the registration workflow does
/// not activate a ZMQ worker (it waits for the worker's connect signal), and a `DELETE`
/// holds the worker's own URL (a DP rank's carries its rank) and removes what stands there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Drain {
    /// No removal drains it.
    None,
    /// A removal drains it, and an addition would put it back in service.
    Reclaimable,
    /// A removal drains it and an addition is not to bring it back (see the type).
    Final,
}

/// One canonical endpoint to remove, carrying every registry worker that shares it.
///
/// DP ranks collapse to one endpoint but hold independent revisions, so a single scalar
/// guard would drop the ranks whose revision differs, leaving them registered against an
/// instance that is already gone.
#[derive(Debug, Clone)]
pub(super) struct RemovalTarget {
    /// One member's parsed address; every member shares its key.
    pub(super) endpoint: Endpoint,
    /// Provider id of the first member the registry yielded; logged only, never matched on
    /// ([`Self::guards`] decide). Members may differ: `grpc://h:p` and `http://h:p`
    /// canonicalize alike.
    pub(super) discovery_id: Option<String>,
    /// `(worker_id, revision)` as observed in this snapshot, one per rank.
    pub(super) guards: Vec<(WorkerId, u64)>,
}

/// Snapshot the registry workers this provider owns: locally registered (never
/// mesh-imported) and stamped with this provider's label. Manual and static workers carry
/// no provider label, and another provider's carry its own, so none of them is touched.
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
            // An address the shared parser rejects cannot be safely matched against a
            // published endpoint, so the worker is left alone.
            let endpoint = match Endpoint::parse_with_rank(worker.url()) {
                Ok((endpoint, _)) => endpoint,
                Err(e) => {
                    // The address the parser refused reads as its marker, so the
                    // id says which worker was skipped.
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
            })
        })
        .collect()
}

#[derive(Debug, Default)]
pub(super) struct ReconcileActions {
    /// Workers to register: endpoints not owned yet, owned by a different instance, or by the
    /// same one with a different configuration (the Upsert updates it in place).
    pub(super) add: Vec<DiscoveredWorker>,
    /// Workers to remove: endpoint no longer published, held by a different instance, or a
    /// stale registration of the published instance beside its current one.
    pub(super) remove: Vec<RemovalTarget>,
}

/// Diff what a provider publishes against what it owns, by canonical endpoint.
///
/// An owned worker is current when it is the published instance (same `discovery_id`) with
/// the published configuration (same fingerprint) and no removal drains it that an addition
/// reverses: published again, it is added again and the removal, pinned to what it selected,
/// leaves it. An endpoint with a current worker is left alone; any other is added, and one no
/// longer published is removed. A worker that is not current goes by what it is:
/// - **A different instance** (or none recorded) is removed and the published one added; this
///   covers a stale-scheme sibling the same-URL Upsert cannot replace.
/// - **The same instance, stale configuration** is not removed: the Upsert replaces it at its
///   URL in place, whereas a removal would drain it, then delete whatever sits at the URL when
///   the drain ends, by then the updated worker. It is removed only as a leftover beside a
///   current registration whose URL differs, such as the old spelling after a scheme change.
pub(super) fn compute_actions(
    desired: &DesiredState,
    registered: &[OwnedWorker],
) -> ReconcileActions {
    let mut actions = ReconcileActions::default();

    // Taken once per published record, not once per owned rank.
    let fingerprints: HashMap<&EndpointKey, String> = desired
        .workers
        .iter()
        .map(|(key, worker)| (key, worker.fingerprint()))
        .collect();

    let mut has_current: HashSet<EndpointKey> = HashSet::new();
    let mut draining: HashSet<EndpointKey> = HashSet::new();
    let mut leaving: HashSet<EndpointKey> = HashSet::new();
    // The bool marks a not-current worker that is the published instance.
    let mut not_current: Vec<(EndpointKey, &OwnedWorker, bool)> = Vec::new();
    for worker in registered {
        let key = worker.endpoint.key();
        match desired.workers.get(&key) {
            Some(published)
                if worker.discovery_id.as_deref() == Some(published.discovery_id.as_str()) =>
            {
                if worker.spec_hash.as_deref() == fingerprints.get(&key).map(String::as_str) {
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
    // That add would put back every rank, so a rank an addition is not to
    // bring back keeps the endpoint as it stands, and each removal runs on.
    has_current.extend(leaving);

    // One removal per endpoint; each rank keeps its own `(worker_id, revision)` guard.
    let mut remove_by_key: HashMap<EndpointKey, RemovalTarget> = HashMap::new();
    for (key, worker, same_instance) in not_current {
        if same_instance && !has_current.contains(&key) {
            // Updated in place by the add below.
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
    // `HashMap` order is unspecified; sort so a pass submits and logs in a stable order.
    actions
        .remove
        .sort_unstable_by_key(|target| target.endpoint.key());
    for target in &mut actions.remove {
        target
            .guards
            .sort_unstable_by(|a, b| a.0.as_str().cmp(b.0.as_str()));
    }

    for (key, worker) in &desired.workers {
        if !has_current.contains(key) {
            actions.add.push(worker.clone());
        }
    }
    actions
}

/// Turn a published worker into the spec its registration job will carry: compatibility
/// labels first, then provenance (so a provider cannot overwrite ownership), then the
/// settings the host controls.
fn build_worker_spec(
    worker: &DiscoveredWorker,
    kind: DiscoveryKind,
    host: &dyn DiscoveryHost,
) -> WorkerSpec {
    let mut spec = WorkerSpec::new(worker.endpoint.render());
    spec.worker_type = worker.worker_type;
    spec.bootstrap_port = worker.bootstrap_port;
    // Nothing under the reserved prefix is taken from a provider: ownership comes from this
    // module alone.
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
    // Taken from the record, never from this spec, so nothing added here — the
    // API key, the retry budget, compatibility labels — can move it.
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
    // The explicit protocol, which pairing prefers to the one an engine reports about itself
    // (a worker label): what the source states for its rollout outranks how the engine started.
    spec.pairing_protocol.clone_from(&worker.pairing_protocol);
    host.stamp(&mut spec);
    spec
}

/// Drops desired entries whose canonical endpoint is held by a worker this provider does not
/// own (manual, static, another provider's, or mesh-imported), recording a conflict skip for
/// each. `InferencePool` discovery calls it before [`reconcile`], so an `Upsert` never
/// overwrites a foreign worker at the same Pod address and two providers never flap on it.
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

/// One reconcile pass: submit Add/Remove jobs for the gap between the published workers and
/// the registry entries this provider owns.
///
/// `started_at` is the caller's, so the sync-duration metric covers the provider's own
/// snapshot conversion.
pub(super) async fn reconcile(
    desired: &DesiredState,
    kind: DiscoveryKind,
    host: &dyn DiscoveryHost,
    started_at: time::Instant,
) {
    let registered = owned_workers(host, kind);
    let actions = compute_actions(desired, &registered);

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

    // One in-flight job per URL: a pending/processing job owns that worker's
    // transition (a duplicate removal would find it already Draining, skip
    // the settle sleep, and collapse the drain window). Completed/failed
    // statuses do not block, so failures retry on the next pass.
    let in_flight = |url: &str| jobs.job_in_flight(url);
    let removals: Vec<&RemovalTarget> = actions
        .remove
        .iter()
        .filter(|target| !in_flight(&target.endpoint.lookup_form()))
        .collect();
    // A worker listed again is added under the hold of the removal that
    // drains it: a scheme-less address is published in the form its removal
    // was asked under. A registration's hold is the queue's to refuse.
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
             different instance now holds the address, or it is a stale registration \
             beside the current one",
            target.endpoint.redacted(),
            target.guards.len(),
            target.discovery_id.as_deref().unwrap_or("no discovery id")
        );
        // Scheme-less for a network address, so `find_workers_by_url` reaches
        // every spelling the group was registered under. An IPC endpoint keeps
        // its scheme, because its key is a bare socket path that would not
        // parse back.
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
        // Brand-new `InferencePool` URLs (including scheme transitions such as
        // `http://` -> `https://` at a shared `EndpointKey`) register with
        // `CreateOnly` so a concurrent manual/foreign `POST /workers` at that
        // exact URL cannot be overwritten at commit time; updates and draining
        // reclaims at an already-owned exact URL keep `Upsert`.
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
        // The status read above and this submission are two steps, and the
        // pass can wait for a queue slot between them: the claim is taken
        // with the check, so a registration that took the URL since (a
        // `POST`'s) keeps it, and the next pass adds what is still missing.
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
