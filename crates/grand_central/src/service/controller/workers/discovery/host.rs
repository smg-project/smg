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

/// A worker returning to service may be a new process with different cards and labels; a label
/// refresh marks its endpoint so a pass re-registers it.
#[derive(Default)]
pub(crate) struct Owed(Mutex<Marks>);

#[derive(Default)]
struct Marks {
    owed: HashMap<EndpointKey, String>,
    asked: HashSet<EndpointKey>,
}

impl Owed {
    pub(super) fn owe(&self, url: &str) -> bool {
        let Ok((endpoint, _)) = Endpoint::parse_with_rank(url) else {
            return false;
        };
        let mut marks = self.0.lock();
        marks.owed.insert(endpoint.key(), endpoint.render());
        true
    }

    /// A pass skips registration while a job holds that address, including the refresh job until it
    /// ends; keep it owed until free.
    pub(super) fn take_free(
        &self,
        held: impl Fn(&str) -> bool,
        is_desired: impl Fn(&EndpointKey) -> bool,
    ) -> HashSet<EndpointKey> {
        let mut marks = self.0.lock();
        let mut free: HashSet<EndpointKey> = marks
            .owed
            .iter()
            .filter(|(_, form)| !held(form))
            .map(|(endpoint, _)| endpoint.clone())
            .collect();
        marks.owed.retain(|endpoint, _| !free.contains(endpoint));
        free.retain(|endpoint| {
            let keep = is_desired(endpoint);
            if !keep {
                marks.asked.remove(endpoint);
            }
            keep
        });
        marks.asked.extend(free.iter().cloned());
        free
    }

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
    fn workers(&self) -> Vec<(WorkerId, Arc<dyn Worker>)> {
        let mut workers = self.objects.registry().get_all_with_ids();
        workers.retain(|(id, _)| {
            self.objects.remainder(id).is_some_and(
                |row| matches!(&row.maker, Registrant::Provider(by) if by.provider() == DISCOVERY),
            )
        });
        workers
    }

    /// Without a queue the pass cannot request registration, so it spends no marks.
    fn refresh_owed(&self, is_desired: &dyn Fn(&EndpointKey) -> bool) -> HashSet<EndpointKey> {
        let Some(jobs) = self.queue() else {
            return HashSet::new();
        };
        self.owed
            .take_free(|asked| jobs.job_in_flight(asked), is_desired)
    }

    fn origin_of(&self, worker_id: &WorkerId) -> Option<WorkerOrigin> {
        self.objects.registry().origin_of(worker_id)
    }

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
