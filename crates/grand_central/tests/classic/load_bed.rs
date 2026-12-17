//! Shared replay for the two load sheets. A scripted engine backs one worker in the
//! controller's object setup. Exercise the worker crate's monitor for both group polls
//! and eviction when a worker leaves the ready set.

use std::{
    collections::HashMap,
    future::Future,
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use parking_lot::Mutex;
use smg_grand_central::{
    engine::WireModes,
    store::{MemoryStore, Overload, Registrant, WorkerFacts},
    worker_host::{load_monitor, Members, Objects},
};
use smg_worker::{
    common_proto::KvEventBatch,
    connection::engine::{
        AdminAnswer, EngineConnection, EngineConnector, HealthAnswer, LoadRecordStream, ZmqLink,
    },
    health::overload::OverloadThresholds,
    identity::{basic::Worker, builder::rank_url},
    load::monitor::{poll_group_once_for_test, WorkerMonitor},
    registry::WorkerRegistry,
    worker::{
        ConnectionMode, ProfileOptions, RuntimeType, WorkerGroupKey, WorkerLoadResponse,
        WorkerStatus as ObjectStatus, WorkerType,
    },
};

const MODEL: &str = "m";

/// The worker's base address, shared by all rank objects for dialing.
pub const ENGINE: &str = "grpc://w0:9000";

/// The time between two steps of a row, as the recorders set it.
pub const STEP: Duration = Duration::from_secs(1);

/// Shorter than a step so the replay can poll a rank that pushed one step ago.
const INTERVAL: Duration = Duration::from_millis(1);

/// Keep periodic polls outside the scripted steps.
const IDLE: Duration = Duration::from_secs(86_400);

/// Lets the monitor's tasks run until each waits again.
async fn settle() {
    for _ in 0..32 {
        tokio::task::yield_now().await;
    }
}

/// Runs a row's replay on a runtime of its own whose clock stands still.
pub fn paused<T>(replay: impl Future<Output = Result<T, String>>) -> Result<T, String> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .build()
        .map_err(|err| err.to_string())?;
    runtime.block_on(replay)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Laid {
    /// One object at the base address reporting width but no rank.
    Whole,
    /// One object per rank, as in a multi-rank registration.
    Ranks,
    /// One object, for the one rank of its engine the worker stands for.
    Rank(u16),
}

#[derive(Debug, Default)]
struct Engine {
    answer: Mutex<Option<WorkerLoadResponse>>,
}

fn not_scripted<T>() -> Result<T, tonic::Status> {
    Err(tonic::Status::unimplemented(
        "the replay scripts no such call",
    ))
}

#[async_trait]
impl EngineConnection for Engine {
    fn carries_admin_calls(&self) -> bool {
        false
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
        not_scripted()
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        match self.answer.lock().clone() {
            Some(answer) => Ok(answer),
            None => Err(tonic::Status::unavailable("the step scripts no report")),
        }
    }

    async fn flush_cache(&self, _timeout_s: f32) -> Result<AdminAnswer, tonic::Status> {
        not_scripted()
    }

    async fn start_profile(&self, _options: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
        not_scripted()
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
        not_scripted()
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        not_scripted()
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        not_scripted()
    }

    async fn subscribe_kv_events(
        &self,
        _start_seq: u64,
    ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status> {
        not_scripted()
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
        not_scripted()
    }
}

#[derive(Debug)]
struct Dials(Arc<Engine>);

#[async_trait]
impl EngineConnector for Dials {
    async fn connect_grpc(
        &self,
        _base_url: &str,
        _runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        Ok(self.0.clone())
    }

    async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Err("the replay scripts no such connect".to_owned())
    }

    async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
        Ok(())
    }
}

pub struct Bed {
    objects: Arc<Objects<Members>>,
    engine: Arc<Engine>,
    monitor: Arc<WorkerMonitor<Members>>,
    workers: Vec<Arc<dyn Worker>>,
    laid: Laid,
}

impl Bed {
    /// The monitor is stopped until `Self::start`. Each row's own thresholds must reach
    /// its object under any controller defaults, including none.
    pub fn new(
        ranks: u16,
        laid: Laid,
        defaults: OverloadThresholds,
        own: Overload,
    ) -> Result<Self, String> {
        let engine = Arc::new(Engine::default());
        let dials: Arc<dyn EngineConnector> = Arc::new(Dials(Arc::clone(&engine)));
        let objects = Arc::new(
            Objects::new(Arc::new(WorkerRegistry::new()))
                .with_connector(dials)
                .with_host_local_unchecked()
                .with_overload_thresholds(defaults),
        );
        let store = MemoryStore::new();
        let keys: Vec<(String, u16)> = match laid {
            Laid::Ranks if ranks > 1 => (0..ranks)
                .map(|rank| (rank_url(ENGINE, usize::from(rank)), rank))
                .collect(),
            Laid::Rank(rank) => vec![(rank_url(ENGINE, usize::from(rank)), rank)],
            Laid::Whole | Laid::Ranks => vec![(ENGINE.to_string(), 0)],
        };
        for (key, rank) in &keys {
            let facts = WorkerFacts {
                key: key.clone(),
                engine: ENGINE.to_string(),
                incarnation: 1,
                models: vec![MODEL.to_string()],
                dp_rank: *rank,
                dp_size: ranks,
                wire_modes: WireModes::GRPC,
                overload: own,
                ..WorkerFacts::default()
            };
            let written = objects.upsert(&store, facts, Registrant::Control);
            let id = written.ok_or("a write the store did not take")?.id();
            let stored = objects.read_row(id).ok_or("no row behind its write")?;
            objects.connect_row(&store, id, stored.revision);
        }
        let mut workers = Vec::with_capacity(keys.len());
        for (key, _) in &keys {
            let object = objects.registry().get_by_url(key);
            workers.push(object.ok_or_else(|| format!("no object under {key}"))?);
        }
        let monitor = load_monitor(&objects, IDLE);
        Ok(Self {
            objects,
            engine,
            monitor,
            workers,
            laid,
        })
    }

    /// Start before the first step. The initial group poll has no scripted answer and
    /// leaves the empty monitor without a report.
    pub async fn start(&self) {
        self.monitor.start_event_loop();
        settle().await;
    }

    pub fn monitor(&self) -> &Arc<WorkerMonitor<Members>> {
        &self.monitor
    }

    /// The worker's objects: one, or one a rank in rank order.
    pub fn workers(&self) -> &[Arc<dyn Worker>] {
        &self.workers
    }

    /// Poll the group once at `now`. Script `None` to fail the call.
    pub async fn poll(&self, answer: Option<WorkerLoadResponse>, now: Instant) {
        *self.engine.answer.lock() = answer;
        let group = WorkerGroupKey {
            model_id: MODEL.to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Grpc,
        };
        poll_group_once_for_test(&self.monitor, &group, INTERVAL, now).await;
    }

    /// Let the monitor observe the loss of readiness and drop the loads before restoring
    /// readiness for the recorder's next poll.
    pub async fn evict(&self) -> Result<(), String> {
        self.status(ObjectStatus::NotReady)?;
        settle().await;
        self.status(ObjectStatus::Ready)?;
        settle().await;
        Ok(())
    }

    /// Use the registry so the monitor receives the same notification as for a health change.
    fn status(&self, status: ObjectStatus) -> Result<(), String> {
        let registry = self.objects.registry();
        for worker in &self.workers {
            let id = registry
                .get_id_by_url(worker.url())
                .ok_or("a worker with no object")?;
            registry
                .apply_if_revision(&id, worker.revision(), |_| ((), Some(status)))
                .ok_or("an object that moved")?;
        }
        Ok(())
    }

    /// A pushed record goes to the sole object for any rank. With multiple objects,
    /// look up the rank's own object and return `None` if absent.
    pub fn pusher(&self, rank: u16) -> Option<&Arc<dyn Worker>> {
        match self.laid {
            Laid::Ranks if self.workers.len() > 1 => self.workers.get(usize::from(rank)),
            Laid::Whole | Laid::Ranks | Laid::Rank(_) => self.workers.first(),
        }
    }

    /// Verdicts follow object order.
    pub fn verdicts(&self) -> Vec<bool> {
        self.workers
            .iter()
            .map(|worker| worker.is_overloaded())
            .collect()
    }
}
