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
    owed: HashMap<EndpointKey, (String, Option<String>)>,
    asked: HashSet<EndpointKey>,
}

impl Owed {
    pub(super) fn owe(&self, url: &str, id: Option<&str>) -> bool {
        let Ok((endpoint, _)) = Endpoint::parse_with_rank(url) else {
            return false;
        };
        let mut marks = self.0.lock();
        marks
            .owed
            .insert(endpoint.key(), (endpoint.render(), id.map(str::to_owned)));
        true
    }

    /// A pass skips registration while a job holds that address, including the refresh job until it
    /// ends; keep it owed until free.
    #[cfg(test)]
    pub(super) fn take_free(&self, held: impl Fn(&str) -> bool) -> HashSet<EndpointKey> {
        let mut marks = self.0.lock();
        let free: HashSet<EndpointKey> = marks
            .owed
            .iter()
            .filter(|(_, (form, _))| !held(form))
            .map(|(endpoint, _)| endpoint.clone())
            .collect();
        marks.owed.retain(|endpoint, _| !free.contains(endpoint));
        marks.asked.extend(free.iter().cloned());
        free
    }

    pub(super) fn take_one(
        &self,
        endpoint: &EndpointKey,
        id: &str,
        held: impl Fn(&str) -> bool,
    ) -> bool {
        let mut marks = self.0.lock();
        let Some((form, owed)) = marks.owed.get(endpoint) else {
            return false;
        };
        let same = owed.as_deref().is_none_or(|owed| owed == id);
        if same && held(form) {
            return false;
        }
        marks.owed.remove(endpoint);
        if same {
            marks.asked.insert(endpoint.clone());
        }
        same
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

    fn take_refresh(&self, endpoint: &EndpointKey, discovery_id: &str) -> bool {
        self.queue().is_some_and(|jobs| {
            self.owed
                .take_one(endpoint, discovery_id, |asked| jobs.job_in_flight(asked))
        })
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
