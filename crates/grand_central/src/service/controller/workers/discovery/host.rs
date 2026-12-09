//! The registry and job queue a discovery pass reads.

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, OnceLock},
};

use parking_lot::Mutex;
use smg_service_discovery::DiscoveryHost;
use smg_worker::{
    identity::{
        basic::Worker,
        endpoint::{Endpoint, EndpointKey},
    },
    jobs::WorkerJobs,
    registry::{WorkerId, WorkerOrigin, WorkerRegistry},
    worker::WorkerSpec,
};

use super::flags::Credential;
use crate::worker_host::Members;

/// The addresses owed a registration again. A worker that comes back into
/// service may be another engine process at its address, with other cards
/// and labels. The health loop asks the queue for a label refresh there,
/// and the queue owes the address of a row this replica's discovery made
/// ([`Jobs`](super::jobs::Jobs)).
///
/// The host leaves an owed worker out of one pass's list
/// ([`Host::workers`]). A pass registers each address its source publishes
/// and the host does not list, and a registration is an upsert: it dials
/// the worker, reads its cards and labels as the first registration did,
/// and writes the row in place. So the one registration road runs again,
/// with the spec the source publishes now.
///
/// A pass asks no registration of an address that a job holds in the
/// queue, and the refresh job holds the address it owes until it ends. So
/// an address stays owed while a job holds it, and is owed to the first
/// pass that finds it free, and to that pass alone. Where the source lists
/// the worker no more, that pass leaves it and the next takes it out as
/// any other. The addresses stand in this replica's memory: a leader that
/// changes before the pass owes none, and the worker's next return asks
/// again.
///
/// The registration such a pass asks is the read behind a return: the
/// queue's host notes it where the job begins ([`Self::answer`]) and
/// confirms its read.
#[derive(Default)]
pub(crate) struct Owed(Mutex<Marks>);

/// What [`Owed`] holds.
#[derive(Default)]
struct Marks {
    /// The addresses a refresh owes, each beside the form a pass asks its
    /// registration under.
    owed: HashMap<EndpointKey, String>,
    /// The addresses a pass left out of its list, until a registration of
    /// each begins.
    asked: HashSet<EndpointKey>,
}

impl Owed {
    /// Owes the worker at `url` a registration again, each rank of its
    /// engine with it: a pass matches a worker by its endpoint. An address
    /// the shared parser refuses is owed none, as a pass matches none.
    pub(super) fn owe(&self, url: &str) -> bool {
        let Ok((endpoint, _)) = Endpoint::parse_with_rank(url) else {
            return false;
        };
        let mut marks = self.0.lock();
        marks.owed.insert(endpoint.key(), endpoint.render());
        true
    }

    /// The addresses owed that `held` does not hold, taken: one pass reads
    /// them, and each is asked from then on ([`Self::answer`]). `held` is
    /// asked each address in the form a pass asks its registration under,
    /// and an address it holds stays owed.
    pub(super) fn take_free(&self, held: impl Fn(&str) -> bool) -> HashSet<EndpointKey> {
        let mut marks = self.0.lock();
        let free: HashSet<EndpointKey> = marks
            .owed
            .iter()
            .filter(|(_, form)| !held(form))
            .map(|(endpoint, _)| endpoint.clone())
            .collect();
        marks.owed.retain(|endpoint, _| !free.contains(endpoint));
        marks.asked.extend(free.iter().cloned());
        free
    }

    /// Whether a pass left the worker at `url` out of its list and no
    /// registration of the address began since, taken: the registration
    /// that begins now is the read behind the worker's return.
    pub(super) fn answer(&self, url: &str) -> bool {
        let endpoint = Endpoint::parse_with_rank(url);
        endpoint.is_ok_and(|(endpoint, _)| self.0.lock().asked.remove(&endpoint.key()))
    }
}

/// The controller as a host of worker discovery.
pub(crate) struct Host {
    registry: Arc<WorkerRegistry<Members>>,
    credential: Option<Credential>,
    jobs: OnceLock<Arc<dyn WorkerJobs>>,
    owed: Arc<Owed>,
}

impl Host {
    pub(crate) fn new(
        registry: Arc<WorkerRegistry<Members>>,
        credential: Option<Credential>,
    ) -> Self {
        Self {
            registry,
            credential,
            jobs: OnceLock::new(),
            owed: Arc::default(),
        }
    }

    /// The addresses owed a registration again: the queue's host owes
    /// them, and a pass reads them here.
    pub(super) fn owed(&self) -> Arc<Owed> {
        Arc::clone(&self.owed)
    }

    /// The host's job queue, once it stands.
    pub(super) fn queue(&self) -> Option<Arc<dyn WorkerJobs>> {
        self.jobs.get().cloned()
    }

    /// Hands the host its job queue. A queue that stands is kept, and a
    /// second call returns `false`.
    pub(crate) fn set_jobs(&self, jobs: Arc<dyn WorkerJobs>) -> bool {
        self.jobs.set(jobs).is_ok()
    }
}

impl DiscoveryHost for Host {
    /// Every worker the registry holds, less the ones owed a registration
    /// again ([`Owed`]): the pass that reads this list registers them anew.
    /// A worker whose address a job holds is listed as it stands and stays
    /// owed: the pass would ask no registration of it. With no queue a pass
    /// asks nothing, and nothing owed is spent.
    fn workers(&self) -> Vec<(WorkerId, Arc<dyn Worker>)> {
        let mut workers = self.registry.get_all_with_ids();
        let Some(jobs) = self.queue() else {
            return workers;
        };
        let owed = self.owed.take_free(|asked| jobs.job_in_flight(asked));
        if !owed.is_empty() {
            workers.retain(|(_, worker)| {
                let endpoint = Endpoint::parse_with_rank(worker.url());
                !endpoint.is_ok_and(|(endpoint, _)| owed.contains(&endpoint.key()))
            });
        }
        workers
    }

    fn origin_of(&self, worker_id: &WorkerId) -> Option<WorkerOrigin> {
        self.registry.origin_of(worker_id)
    }

    /// The registration queue supplies the budget of connection attempts.
    fn stamp(&self, spec: &mut WorkerSpec) {
        spec.api_key = self.credential.as_ref().map(|key| key.value().to_owned());
    }

    fn jobs(&self) -> Option<Arc<dyn WorkerJobs>> {
        self.queue()
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/service/controller/workers/discovery/host/tests.rs"]
mod tests;
