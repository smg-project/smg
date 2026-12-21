use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, OnceLock},
};

use parking_lot::Mutex;
use smg_service_discovery::{DiscoveryHost, DISCOVERY_ID_LABEL};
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

    /// Stands in for a pass in tests, taking every unheld mark regardless of discovery id.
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

    /// Consumes a refresh mark for the worker standing under `id` once its address is free: a mark
    /// owed under another id is dropped, and a matching mark whose address a job holds stays owed.
    fn take_one(&self, key: &EndpointKey, id: &str, held: impl Fn(&str) -> bool) -> bool {
        let mut marks = self.0.lock();
        let Some((form, owed)) = marks.owed.get(key) else {
            return false;
        };
        let same = owed.as_deref().is_none_or(|owed| owed == id);
        if same && held(form) {
            return false;
        }
        marks.owed.remove(key);
        if same {
            marks.asked.insert(key.clone());
        }
        same
    }

    /// Drops marks with no matching discovery row, confirmed under the holder's turn.
    pub(super) fn retain_standing(&self, objects: &Objects<Members>) {
        self.retain_in_scope(objects, None);
    }

    /// Drops `url`'s mark if no matching discovery row stands at its endpoint or ranks.
    pub(super) fn retain_standing_for(&self, objects: &Objects<Members>, url: &str) {
        self.retain_in_scope(objects, Some(url));
    }

    fn retain_in_scope(&self, objects: &Objects<Members>, only: Option<&str>) {
        let (wanted, engines) = match only {
            None => (self.0.lock().owed.keys().cloned().collect(), None),
            Some(url) => {
                let Ok((ep, rank)) = Endpoint::parse_with_rank(url) else {
                    return;
                };
                let key = ep.key();
                if !self.0.lock().owed.contains_key(&key) {
                    return;
                }
                let s = url.trim();
                let raw = rank.and_then(|_| s.rsplit_once('@')).map_or(s, |(b, _)| b);
                let mut addrs: Vec<String> = if ep.is_ipc() {
                    vec![ep.lookup_form(), raw.to_owned(), s.to_owned()]
                } else {
                    ["http://", "https://", "grpc://", "grpcs://", "tcp://", ""]
                        .into_iter()
                        .map(|p| format!("{p}{}", key.as_str()))
                        .chain([raw.to_owned()])
                        .collect()
                };
                addrs.sort_unstable();
                addrs.dedup();
                (HashSet::from([key]), Some(addrs))
            }
        };
        if wanted.is_empty() {
            return;
        }
        let visit = |live: &mut HashMap<EndpointKey, Vec<Option<String>>>, w: &dyn Worker| {
            if let Ok((ep, _)) = Endpoint::parse_with_rank(w.url()) {
                let key = ep.key();
                if wanted.contains(&key) {
                    let id = w.metadata().spec.labels.get(DISCOVERY_ID_LABEL).cloned();
                    live.entry(key).or_default().push(id);
                }
            }
        };
        objects.with_discovery_workers(engines.as_deref(), HashMap::new(), visit, |live| {
            self.0.lock().owed.retain(|k, (_, o)| {
                !wanted.contains(k) || live.get(k).is_some_and(|i| o.is_none() || i.contains(o))
            });
        });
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
        self.owed.retain_standing(&self.objects);
        workers
    }

    fn take_refresh(&self, key: &EndpointKey, id: &str) -> bool {
        self.queue()
            .is_some_and(|jobs| self.owed.take_one(key, id, |url| jobs.job_in_flight(url)))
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
