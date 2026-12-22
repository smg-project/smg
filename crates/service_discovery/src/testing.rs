#[cfg(feature = "kubernetes")]
use std::collections::BTreeMap;
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use async_trait::async_trait;
#[cfg(feature = "kubernetes")]
use k8s_openapi::{
    api::core::v1::{Pod, PodCondition, PodSpec, PodStatus},
    apimachinery::pkg::apis::meta::v1::ObjectMeta,
};
use openai_protocol::{model_card::ModelCard, worker::WorkerSpec};
use parking_lot::Mutex;
use smg_worker::{
    identity::basic::Worker,
    jobs::{WorkerJobAsker, WorkerJobs, WorkerRegistrationMode},
    registry::{WorkerId, WorkerOrigin},
    test_support::{BasicWorkerBuilder, WorkerRegistry},
};

use super::host::DiscoveryHost;

pub const STAMPED_API_KEY: &str = "host-key";
pub const STAMPED_ATTEMPTS: u32 = 7;

pub struct TestHost {
    pub registry: Arc<WorkerRegistry>,
    jobs: Option<Arc<RecordedJobs>>,
}

impl TestHost {
    pub fn without_a_queue() -> Arc<Self> {
        Arc::new(Self {
            registry: Arc::new(WorkerRegistry::new()),
            jobs: None,
        })
    }

    pub fn recording() -> (Arc<Self>, Arc<RecordedJobs>) {
        Self::over(Arc::new(WorkerRegistry::new()), RecordedJobs::default())
    }

    pub fn applying() -> (Arc<Self>, Arc<RecordedJobs>) {
        let registry = Arc::new(WorkerRegistry::new());
        let jobs = RecordedJobs {
            applies_to: Some(Arc::clone(&registry)),
            ..RecordedJobs::default()
        };
        Self::over(registry, jobs)
    }

    fn over(registry: Arc<WorkerRegistry>, jobs: RecordedJobs) -> (Arc<Self>, Arc<RecordedJobs>) {
        let jobs = Arc::new(jobs);
        let host = Arc::new(Self {
            registry,
            jobs: Some(Arc::clone(&jobs)),
        });
        (host, jobs)
    }
}

impl DiscoveryHost for TestHost {
    fn workers(&self) -> Vec<(WorkerId, Arc<dyn Worker>)> {
        self.registry.get_all_with_ids()
    }

    fn origin_of(&self, worker_id: &WorkerId) -> Option<WorkerOrigin> {
        self.registry.origin_of(worker_id)
    }

    fn stamp(&self, spec: &mut WorkerSpec) {
        spec.api_key = Some(STAMPED_API_KEY.to_string());
        spec.max_connection_attempts = STAMPED_ATTEMPTS;
    }

    fn jobs(&self) -> Option<Arc<dyn WorkerJobs>> {
        self.jobs
            .as_ref()
            .map(|jobs| Arc::clone(jobs) as Arc<dyn WorkerJobs>)
    }
}

#[derive(Debug, Clone)]
pub enum Queued {
    Add {
        spec: Box<WorkerSpec>,
        mode: WorkerRegistrationMode,
        asker: WorkerJobAsker,
        expected_pool_tls_digest: Option<[u8; 32]>,
    },
    Remove {
        url: String,
        guards: Vec<(WorkerId, u64)>,
        asker: WorkerJobAsker,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Hold {
    Registration,
    AnotherJob,
}

#[derive(Default)]
struct Queue {
    queued: Vec<Queued>,
    refused: Vec<String>,
    held: HashMap<String, Hold>,
    held_after_a_read: HashSet<String>,
    slow: HashSet<String>,
    waiting: Vec<(WorkerSpec, WorkerRegistrationMode)>,
}

/// Unlike a host's queue, its removal takes each worker a guard names whatever its revision, where
/// a host's queue takes it at the guard's revision alone.
#[derive(Default)]
pub struct RecordedJobs {
    queue: Mutex<Queue>,
    applies_to: Option<Arc<WorkerRegistry>>,
}

impl RecordedJobs {
    pub fn queued(&self) -> Vec<Queued> {
        self.queue.lock().queued.clone()
    }

    pub fn refused(&self) -> Vec<String> {
        self.queue.lock().refused.clone()
    }

    pub fn hold(&self, url: &str) {
        self.hold_as(url, Hold::Registration);
    }

    pub fn hold_for_another_job(&self, url: &str) {
        self.hold_as(url, Hold::AnotherJob);
    }

    fn hold_as(&self, url: &str, hold: Hold) {
        self.queue.lock().held.insert(url.to_string(), hold);
    }

    pub fn hold_after_the_next_read(&self, url: &str) {
        self.queue.lock().held_after_a_read.insert(url.to_string());
    }

    pub fn register_at_release(&self, url: &str) {
        self.queue.lock().slow.insert(url.to_string());
    }

    pub fn release(&self, url: &str) {
        let landed: Vec<(WorkerSpec, WorkerRegistrationMode)> = {
            let mut queue = self.queue.lock();
            queue.held.remove(url);
            let (landed, waiting) = queue
                .waiting
                .drain(..)
                .partition(|(spec, _)| spec.url == url);
            queue.waiting = waiting;
            landed
        };
        for (spec, mode) in landed {
            self.register_with_mode(spec, &mode);
        }
    }

    fn register_with_mode(&self, spec: WorkerSpec, mode: &WorkerRegistrationMode) {
        if let Some(registry) = &self.applies_to {
            let needs_model = spec.models.is_wildcard()
                && !spec.labels.contains_key("model_id")
                && !spec.labels.contains_key("served_model_name");
            let mut builder = BasicWorkerBuilder::from_spec(spec);
            if needs_model {
                // `TestHost::applying` simulates a completed registration without
                // dialing the engine, so stamp a model identity as a successful
                // `discover_metadata` step would.
                builder = builder.model(ModelCard::new("test-model"));
            }
            let worker = Arc::new(builder.build());
            match mode {
                WorkerRegistrationMode::CreateOnly => {
                    let _ = registry.register(worker);
                }
                WorkerRegistrationMode::Upsert | WorkerRegistrationMode::ReplaceById { .. } => {
                    registry.register_or_replace(worker);
                }
            }
        }
    }
}

#[async_trait]
impl WorkerJobs for RecordedJobs {
    async fn remove_workers_at(
        &self,
        url: String,
        guards: Vec<(WorkerId, u64)>,
        asker: WorkerJobAsker,
    ) -> Result<(), String> {
        if let Some(registry) = &self.applies_to {
            for (worker_id, _) in &guards {
                registry.remove(worker_id);
            }
        }
        self.queue
            .lock()
            .queued
            .push(Queued::Remove { url, guards, asker });
        Ok(())
    }

    async fn refresh_worker_labels(
        &self,
        _url: String,
        _asker: WorkerJobAsker,
    ) -> Result<bool, String> {
        Ok(true)
    }

    async fn add_worker(
        &self,
        spec: WorkerSpec,
        mode: WorkerRegistrationMode,
        asker: WorkerJobAsker,
    ) -> Result<bool, String> {
        self.add_worker_with_pool_tls_digest(spec, mode, asker, None)
            .await
    }

    async fn add_worker_with_pool_tls_digest(
        &self,
        spec: WorkerSpec,
        mode: WorkerRegistrationMode,
        asker: WorkerJobAsker,
        expected_pool_tls_digest: Option<[u8; 32]>,
    ) -> Result<bool, String> {
        let mode_for_apply = mode.clone();
        let lands_now = {
            let mut queue = self.queue.lock();
            if queue.held.get(&spec.url) == Some(&Hold::Registration) {
                queue.refused.push(spec.url);
                return Ok(false);
            }
            queue.queued.push(Queued::Add {
                spec: Box::new(spec.clone()),
                mode,
                asker,
                expected_pool_tls_digest,
            });
            if queue.slow.remove(&spec.url) {
                queue.held.insert(spec.url.clone(), Hold::Registration);
                queue.waiting.push((spec.clone(), mode_for_apply.clone()));
                false
            } else {
                true
            }
        };
        if lands_now {
            self.register_with_mode(spec, &mode_for_apply);
        }
        Ok(true)
    }

    fn job_in_flight(&self, url: &str) -> bool {
        let mut queue = self.queue.lock();
        if queue.held.contains_key(url) {
            return true;
        }
        if queue.held_after_a_read.remove(url) {
            queue.held.insert(url.to_string(), Hold::Registration);
        }
        false
    }
}

#[cfg(feature = "kubernetes")]
pub fn make_labeled_pod(name: &str, ip: &str, labels: &[(&str, &str)]) -> Pod {
    let mut label_map = BTreeMap::new();
    for &(k, v) in labels {
        label_map.insert(k.to_string(), v.to_string());
    }
    Pod {
        metadata: ObjectMeta {
            name: Some(name.to_string()),
            uid: Some(format!("uid-{name}")),
            labels: Some(label_map),
            ..Default::default()
        },
        spec: Some(PodSpec::default()),
        status: Some(PodStatus {
            pod_ip: Some(ip.to_string()),
            phase: Some("Running".to_string()),
            conditions: Some(vec![PodCondition {
                type_: "Ready".to_string(),
                status: "True".to_string(),
                last_probe_time: None,
                last_transition_time: None,
                message: None,
                reason: None,
                observed_generation: None,
            }]),
            ..Default::default()
        }),
    }
}

#[cfg(test)]
#[path = "../tests/unit/testing/tests.rs"]
mod tests;
