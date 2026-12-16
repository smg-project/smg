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
    registry::{WorkerId, WorkerOrigin},
    worker::WorkerSpec,
};

use super::flags::Credential;
use crate::{
    store::Registrant,
    worker_host::{Members, Objects, DISCOVERY},
};

/// A worker returning to service may be a new process with different cards and labels.
/// For rows discovered here, a label refresh marks the endpoint for [`Host::workers`]
/// to omit on the first pass that finds it free. If the source still lists it, the
/// pass requests registration to reread cards and labels and update the row in place
/// using the source's current spec. Otherwise that pass leaves it alone and the next
/// can remove it.
///
/// A new leader does not inherit this replica's marks. The next return asks again.
#[derive(Default)]
pub(crate) struct Owed(Mutex<Marks>);

#[derive(Default)]
struct Marks {
    /// Keyed by endpoint, with the address as submitted for registration.
    owed: HashMap<EndpointKey, String>,
    /// Endpoints omitted once and awaiting the start of registration.
    asked: HashSet<EndpointKey>,
}

impl Owed {
    /// A pass matches all ranks of an engine by endpoint. URLs the shared parser
    /// rejects cannot match and get no mark.
    pub(super) fn owe(&self, url: &str) -> bool {
        let Ok((endpoint, _)) = Endpoint::parse_with_rank(url) else {
            return false;
        };
        let mut marks = self.0.lock();
        marks.owed.insert(endpoint.key(), endpoint.render());
        true
    }

    /// `held` gets the address in registration form. A pass skips registration while
    /// a job holds that address, including the refresh job until it ends. Keep it
    /// owed until free, then mark it asked for [`Self::answer`].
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

    /// The first registration to start for an omitted endpoint consumes its mark
    /// so the queue can confirm the read after a return.
    pub(super) fn answer(&self, url: &str) -> bool {
        let endpoint = Endpoint::parse_with_rank(url);
        endpoint.is_ok_and(|(endpoint, _)| self.0.lock().asked.remove(&endpoint.key()))
    }
}

pub(crate) struct Host {
    objects: Arc<Objects<Members>>,
    credential: Option<Credential>,
    jobs: OnceLock<Arc<dyn WorkerJobs>>,
    owed: Arc<Owed>,
}

impl Host {
    pub(crate) fn new(objects: Arc<Objects<Members>>, credential: Option<Credential>) -> Self {
        Self {
            objects,
            credential,
            jobs: OnceLock::new(),
            owed: Arc::default(),
        }
    }

    pub(super) fn owed(&self) -> Arc<Owed> {
        Arc::clone(&self.owed)
    }

    pub(super) fn queue(&self) -> Option<Arc<dyn WorkerJobs>> {
        self.jobs.get().cloned()
    }

    /// A second call returns `false` and keeps the original queue.
    pub(crate) fn set_jobs(&self, jobs: Arc<dyn WorkerJobs>) -> bool {
        self.jobs.set(jobs).is_ok()
    }
}

impl DiscoveryHost for Host {
    /// The workers whose rows this provider made, whatever labels other rows
    /// carry. Omit free addresses marked by [`Owed`]. Without a queue the pass
    /// cannot request registration, so it spends no marks.
    fn workers(&self) -> Vec<(WorkerId, Arc<dyn Worker>)> {
        let mut workers = self.objects.registry().get_all_with_ids();
        workers.retain(|(id, _)| {
            self.objects.remainder(id).is_some_and(
                |row| matches!(&row.maker, Registrant::Provider(by) if by.provider() == DISCOVERY),
            )
        });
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
        self.objects.registry().origin_of(worker_id)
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
